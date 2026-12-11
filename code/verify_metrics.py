"""Run reproducible synthetic checks for the MI2LaTeX evaluation protocol."""

import argparse
import json
import subprocess
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw

from metrics import (
    FormulaRenderer, _bidm_error, _edit_distance, corpus_bleu, evaluate_predictions, image_scores, sentence_bleu,
)


def reference_distance(source, target):
    previous = list(range(len(target) + 1))
    for i, left in enumerate(source, start=1):
        current = [i]
        for j, right in enumerate(target, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def verify(bidm):
    random = Random(123)
    for _ in range(1000):
        source = [random.randrange(5) for _ in range(random.randrange(40))]
        target = [random.randrange(5) for _ in range(random.randrange(40))]
        assert _edit_distance(source, target) == reference_distance(source, target)

    full = ["x", "^", "2", "+", "1"]
    assert sentence_bleu(["x"], ["x"]) == 1.0
    assert sentence_bleu(["x"], []) == 0.0
    assert sentence_bleu(list("abcd"), list("wxyz")) == 0.0
    assert sentence_bleu(list("abcd"), list("wxyz"), add_one=True) > 0.0
    assert corpus_bleu([["<bos>", *full, "<eos>"]], [full]) == 100.0
    assert corpus_bleu([["x"]], [["x"]]) == 0.0

    gold = Image.new("L", (30, 12), 255)
    draw = ImageDraw.Draw(gold)
    draw.rectangle((0, 0, 9, 11), fill=0)
    draw.rectangle((16, 0, 29, 11), fill=0)
    compact = Image.new("L", (24, 12), 0)
    blank_column_checks = {
        "identical": image_scores(gold, gold),
        "six_removed_white_columns": image_scores(gold, compact),
        "six_inserted_white_columns": image_scores(compact, gold),
        "missing_prediction": image_scores(gold, None),
    }
    assert blank_column_checks["identical"] == (0, 30, True, True)
    assert blank_column_checks["six_removed_white_columns"] == (6, 30, False, True)
    assert blank_column_checks["six_inserted_white_columns"] == (6, 30, False, True)
    assert blank_column_checks["missing_prediction"] == (30, 30, False, False)

    extra_ink = Image.new("L", (30, 12), 255)
    extra_ink.paste(compact)
    ImageDraw.Draw(extra_ink).rectangle((24, 0, 29, 5), fill=0)
    assert image_scores(compact, extra_ink) == image_scores(extra_ink, compact) == (6, 30, False, False)
    extra_height = Image.new("L", (24, 13), 255)
    extra_height.paste(compact)
    assert image_scores(compact, extra_height) == (0, 24, False, False)

    base = {"tokens": full, "original_formula": "x^2+1"}
    invalid = r"\undefinedcheckcommand"
    predictions = [
        dict(base, id="same_formula", prediction_tokens=full, prediction="x^2+1"),
        dict(base, id="changed_symbol", prediction_tokens=["x", "2", "+", "1"], prediction="x2+1"),
        dict(base, id="invalid_prediction", prediction_tokens=[invalid], prediction=invalid),
        dict(base, id="invalid_gold", prediction_tokens=full, prediction="x^2+1",
             original_formula=invalid),
        dict(base, id="empty_prediction", prediction_tokens=[], prediction=""),
    ]
    with TemporaryDirectory() as temporary:
        details_path = Path(temporary) / "results.jsonl"
        summary = evaluate_predictions(predictions, workers=3, bidm=bidm, details_path=details_path)
        rows = {row["id"]: row for row in map(json.loads, details_path.read_text().splitlines())}
    assert summary["image_samples"] == 4
    assert summary["gold_render_failures"] == 1
    assert summary["prediction_render_failures"] == 2
    assert rows["same_formula"]["image_match"] is True
    assert rows["changed_symbol"]["image_match"] is False
    assert rows["invalid_prediction"]["image_edit_similarity"] == 0.0
    assert rows["invalid_gold"]["image_edit_similarity"] is None
    assert rows["empty_prediction"]["prediction_render_status"] == "missing"
    if bidm:
        assert summary["imege_samples"] == 2
        assert summary["imege_valid_gold_samples"] == 4
        assert summary["imege_measured_coverage"] == 0.5
        assert summary["imege_score"] * 2 == summary["imege_score_measured"]
        assert rows["same_formula"]["imege_error_percent"] == 0.0
        assert rows["changed_symbol"]["imege_error_percent"] > 0.0
        assert rows["invalid_prediction"]["imege_score"] == 0.0
        assert rows["empty_prediction"]["imege_status"] == "invalid_prediction"

    rasterize = FormulaRenderer.rasterize

    def fail_one_raster(renderer, directory, dpi):
        if "x2+1" in (directory / "formula.tex").read_text():
            raise subprocess.CalledProcessError(1, "rasterizer")
        return rasterize(renderer, directory, dpi)

    with patch.object(FormulaRenderer, "rasterize", fail_one_raster):
        partial = evaluate_predictions(predictions[:2], workers=2)
    assert partial["image_samples"] == 2 and partial["prediction_render_failures"] == 1
    assert partial["image_status"] == "incomplete_tool_failure" and partial["image_match"] is None

    no_normalized_gold = dict(predictions[0], id="image_only", tokens=[], text_reference_status="empty_normalized")
    reference_coverage = evaluate_predictions([predictions[0], no_normalized_gold])
    assert reference_coverage["text_reference_samples"] == 1 and reference_coverage["image_samples"] == 2
    bidm_failure = None
    if bidm:
        def fail_different_pair(executable, gold, prediction, timeout):
            if gold != prediction:
                raise subprocess.TimeoutExpired("BIDM", timeout)
            return _bidm_error(executable, gold, prediction, timeout)

        with patch("metrics._bidm_error", side_effect=fail_different_pair):
            bidm_failure = evaluate_predictions(predictions[:2], bidm=bidm)
        assert bidm_failure["imege_status"] == "incomplete_tool_failure" and bidm_failure["imege_score"] is None
        assert bidm_failure["imege_score_measured"] == 100.0 and bidm_failure["imege_bidm_failures"] == 1
    return {
        "status": "passed",
        "seed": 123,
        "random_reference_edit_distance_pairs": 1000,
        "column_checks_fields": ["edit_distance", "normalization_width", "match", "match_without_spaces"],
        "column_checks": blank_column_checks,
        "formula_checks_metrics": summary,
        "formula_checks_rows": rows,
        "rasterizer_failure_check": partial["image_status"],
        "bidm_failure_check": bidm_failure["imege_status"] if bidm_failure else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bidm", type=Path, help="Author's BIDM executable")
    parser.add_argument("--output", type=Path, help="Write verification evidence to JSON")
    args = parser.parse_args()
    result = json.dumps(verify(args.bidm), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
