"""Token and rendered-image evaluation for MI2LaTeX predictions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from math import exp, log
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

from PIL import Image, ImageChops


SPECIAL_TOKENS = {"<bos>", "<eos>", "<pad>"}


def _content_tokens(tokens):
    return [token for token in tokens if token not in SPECIAL_TOKENS]


def _ngram_counts(reference, hypothesis, order):
    ref_ngrams = Counter(zip(*(reference[i:] for i in range(order))))
    hyp_ngrams = Counter(zip(*(hypothesis[i:] for i in range(order))))
    return sum((ref_ngrams & hyp_ngrams).values()), sum(hyp_ngrams.values())


def _brevity_penalty(reference_length, hypothesis_length):
    return exp(min(0.0, 1.0 - reference_length / hypothesis_length))


def sentence_bleu(reference: list[str], hypothesis: list[str], *, add_one=False) -> float:
    """Return effective-order sentence BLEU on [0, 1], with optional add-one smoothing."""
    reference = _content_tokens(reference)
    hypothesis = _content_tokens(hypothesis)
    effective_order = min(4, len(hypothesis))
    if effective_order == 0:
        return 0.0
    log_precision = 0.0
    for order in range(1, effective_order + 1):
        matches, total = _ngram_counts(reference, hypothesis, order)
        if not matches and not add_one:
            return 0.0
        log_precision += log((matches + add_one) / (total + add_one))
    penalty = _brevity_penalty(len(reference), len(hypothesis))
    return penalty * exp(log_precision / effective_order)


def corpus_bleu(references, hypotheses) -> float:
    """Return case-sensitive, unsmoothed corpus BLEU-4 on the 0–100 scale."""
    matches, totals = [0] * 4, [0] * 4
    reference_length = hypothesis_length = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        reference = _content_tokens(reference)
        hypothesis = _content_tokens(hypothesis)
        reference_length += len(reference)
        hypothesis_length += len(hypothesis)
        for index in range(4):
            correct, count = _ngram_counts(reference, hypothesis, index + 1)
            matches[index] += correct
            totals[index] += count
    if not all(matches):
        return 0.0
    log_precision = sum(log(match / total) for match, total in zip(matches, totals))
    penalty = _brevity_penalty(reference_length, hypothesis_length)
    return 100 * penalty * exp(log_precision / 4)


# Use exact binary columns for the two match metrics described in paper §5.2.
def _edit_distance(source, target):
    """Compute Levenshtein distance with adjacent row differences as bit masks."""
    if source == target:
        return 0
    masks = {}
    for index, value in enumerate(target):
        masks[value] = masks.get(value, 0) | (1 << index)
    width_mask = (1 << len(target)) - 1
    rising, falling = width_mask, 0
    for value in source:
        equal = masks.get(value, 0)
        vertical = equal | falling
        horizontal = (((equal & rising) + rising) ^ rising) | equal
        positive = falling | ~(horizontal | rising)
        negative = rising & horizontal
        positive = (positive << 1) | 1
        negative <<= 1
        rising = (negative | ~(vertical | positive)) & width_mask
        falling = (positive & vertical) & width_mask
    return len(source) + rising.bit_count() - falling.bit_count()


def _columns(image, height):
    width, own_height = image.size
    pixels = image.convert("L").tobytes()
    columns = []
    for x in range(width):
        column = 0
        for pixel in pixels[x::width]:
            column = (column << 1) | (pixel <= 128)
        columns.append(column << (height - own_height))
    return columns


def image_scores(gold: Image.Image, predicted: Image.Image | None):
    """Return column edit distance, normalization width, and strict binary match flags."""
    if predicted is None:
        return gold.width, gold.width, False, False
    height = max(gold.height, predicted.height)
    reference = _columns(gold, height)
    hypothesis = _columns(predicted, height)
    distance = _edit_distance(reference, hypothesis)
    same_height = gold.height == predicted.height
    match = same_height and reference == hypothesis
    reference_no_spaces = [column for column in reference if column]
    hypothesis_no_spaces = [column for column in hypothesis if column]
    match_no_spaces = same_height and reference_no_spaces == hypothesis_no_spaces
    return distance, max(gold.width, predicted.width), match, match_no_spaces


TEX_TEMPLATE = r"""
\documentclass[12pt]{article}
\pagestyle{empty}
\usepackage{amsmath%s}
\newcommand{\mymatrix}[1]{\begin{matrix}#1\end{matrix}}
\newcommand{\mypmatrix}[1]{\begin{pmatrix}#1\end{pmatrix}}
\begin{document}
\begin{displaymath}
%s
\end{displaymath}
\end{document}
"""
IMAGE_DPI = 200
IMEGE_DPI = 600
IM2MARKUP_COMMIT = "63e7a5c921c29ec63da93e9c807c3625d5460e81"
TEX_ENV = {**os.environ, "openin_any": "p", "openout_any": "p"}
TIMEOUT = 20
BIDM_TIMEOUT = 150
PDFIUM_LOCK = Lock()


@dataclass(frozen=True)
class RenderResult:
    status: str
    path: Path | None = None
    reason: str | None = None


def _formula_source(formula):
    formula = formula.strip().strip("%")
    formula = re.sub(r"\\(pmatrix|matrix)(?![A-Za-z])", r"\\my\1", formula)
    formula = re.sub(r"(\\[hv]space\*?\s*\{)([^{}]*)\}",
                     lambda match: match[1] + match[2].replace(" ", "") + "}", formula)
    return formula or r"\hspace{1cm}"


def _run(args, *, cwd=None, env=None, check=True, timeout=TIMEOUT):
    return subprocess.run(args, cwd=cwd, env=env, check=check, timeout=timeout,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace")


class FormulaRenderer:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.tex = shutil.which("pdflatex")
        if not self.tex:
            raise RuntimeError("Image evaluation requires pdflatex in PATH")
        self.tex_version = _run([self.tex, "--version"]).stdout.splitlines()[0]
        self.rasterizer = os.getenv("MI2LATEX_RASTERIZER", "poppler")
        if self.rasterizer == "poppler":
            self.poppler = shutil.which("pdftoppm")
            if not self.poppler:
                raise RuntimeError("Image evaluation requires Poppler pdftoppm in PATH")
            self.rasterizer_version = _run([self.poppler, "-v"]).stdout.splitlines()[0]
        elif self.rasterizer == "pdfium":
            import pypdfium2

            self.pdfium = pypdfium2
            self.rasterizer_version = version("pypdfium2")
        else:
            raise ValueError(f"Unknown rasterizer {self.rasterizer!r}. Choose poppler or pdfium")

    def rasterize(self, directory, dpi):
        if self.rasterizer == "poppler":
            _run([self.poppler, "-gray", "-singlefile", "-r", str(dpi), "formula.pdf", "page"], cwd=directory)
            with Image.open(directory / "page.pgm") as page:
                return page.convert("L")
        # PDFium requires serialization across threads. Return a copied Pillow image.
        with PDFIUM_LOCK:
            with self.pdfium.PdfDocument(directory / "formula.pdf") as document:
                page = document[0]
                try:
                    bitmap = page.render(scale=dpi / 72, grayscale=True)
                    try:
                        return bitmap.to_pil().convert("L")
                    finally:
                        bitmap.close()
                finally:
                    page.close()

    def render(self, formula, *, imege=False):
        if not formula or not formula.strip():
            return RenderResult("missing", reason="Empty or absent LaTeX")
        dpi = IMEGE_DPI if imege else IMAGE_DPI
        packages = ",amssymb,amsfonts" if imege else ""
        source = TEX_TEMPLATE % (packages, _formula_source(formula))
        cache_key = sha256(
            f"v2\n{self.tex_version}\n{self.rasterizer}\n{self.rasterizer_version}\n{dpi}\n{source}".encode()
        )
        result = self.directory / (cache_key.hexdigest() + (".pgm" if imege else ".png"))
        if result.is_file():
            try:
                with Image.open(result) as cached:
                    cached.load()
            except OSError:
                pass  # Rebuild an unreadable cache entry.
            else:
                return RenderResult("rendered", result)
        with TemporaryDirectory(dir=self.directory, prefix="render-") as temporary:
            working = Path(temporary)
            (working / "formula.tex").write_text(source, encoding="utf-8")
            try:
                tex = _run([self.tex, "-no-shell-escape", "-interaction=nonstopmode",
                            "-halt-on-error", "-file-line-error", "formula.tex"],
                           cwd=working, env=TEX_ENV, check=False)
            except subprocess.TimeoutExpired:
                return RenderResult("tool_error", reason="pdflatex timed out")
            except OSError as exc:
                return RenderResult("tool_error", reason=f"pdflatex failed: {exc}")
            if tex.returncode or not (working / "formula.pdf").is_file():
                reason = next((line for line in tex.stdout.splitlines()
                               if "formula.tex:" in line or line.startswith("!")), "No PDF generated")
                if re.search(r"File `[^']+\.(?:sty|cls|tfm)' not found|I can't write on file",
                             tex.stdout):
                    return RenderResult("tool_error", reason=reason)
                return RenderResult("invalid_formula", reason=reason)
            try:
                gray = self.rasterize(working, dpi)
            except (subprocess.SubprocessError, OSError, Image.DecompressionBombError, RuntimeError) as exc:
                return RenderResult("tool_error", reason=f"{self.rasterizer} could not rasterize the PDF: {exc}")
            bbox = ImageChops.invert(gray).getbbox()
            if not bbox:
                return RenderResult("blank", reason="The rendered formula has no ink")
            cropped = gray.crop(bbox)
            artifact = working / result.name
            cropped.save(artifact)
            artifact.replace(result)
        return RenderResult("rendered", result)


def _bidm_error(executable, gold, prediction, timeout=BIDM_TIMEOUT):
    rates = []
    for first, second in [(prediction, gold), (gold, prediction)]:
        score = _run([executable, str(first), str(second), "35", "31", "-i", "2"],
                     timeout=timeout)
        rate = float(score.stdout.strip())
        if not 0 <= rate <= 1:
            raise ValueError(f"BIDM returned an invalid rate of {rate}")
        rates.append(rate)
    precision, recall = rates
    similarity = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(f"{100 * (1 - similarity):.2f}")


def resolve_bidm(bidm=None, *, required=False):
    configured = bidm or os.getenv("MI2LATEX_BIDM")
    executable = shutil.which(os.fspath(configured)) if configured else shutil.which("bidm")
    if not executable and (required or configured):
        raise RuntimeError("Set --bidm or MI2LATEX_BIDM to the executable built in METRICS.md")
    return str(Path(executable).resolve()) if executable else None


def _check_renderer(renderer, bidm, timeout):
    formula = r"\frac{x^2+1}{\alpha}"
    trial = renderer.render(formula)
    if not trial.path:
        raise RuntimeError(f"Image preflight failed: {trial.reason}")
    if bidm:
        trial = renderer.render(formula + r"+\mathbb{R}", imege=True)
        if not trial.path or _bidm_error(bidm, trial.path, trial.path, timeout) != 0.0:
            raise RuntimeError(f"IMEGE preflight failed on an identical formula pair: {trial.reason}")


def check_evaluation_dependencies(bidm=None, *, require_bidm=False, bidm_timeout=BIDM_TIMEOUT):
    executable = resolve_bidm(bidm, required=require_bidm)
    if bidm_timeout <= 0:
        raise ValueError("BIDM timeout must be positive")
    with TemporaryDirectory(prefix="mi2latex-preflight-") as temporary:
        _check_renderer(FormulaRenderer(temporary), executable, bidm_timeout)
    return executable


def _score_rendered_rows(records, renderer, workers, bidm, bidm_timeout):
    _check_renderer(renderer, bidm, bidm_timeout)
    pairs = [
        (row.get("original_formula") if row.get("image_reference_status", "ok") == "ok" else None,
         row.get("prediction"))
        for row in records
    ]
    formulas = dict.fromkeys(formula for pair in pairs for formula in pair)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def render_formula(formula):
            ordinary = renderer.render(formula)
            high_resolution = renderer.render(formula, imege=True) if bidm else None
            return ordinary, high_resolution

        rendered = dict(zip(formulas, pool.map(render_formula, formulas), strict=True))

        def score(pair):
            reference, prediction = pair
            gold, imege_gold = rendered[reference]
            predicted, imege_predicted = rendered[prediction]
            details = {
                "gold_render_status": gold.status,
                "gold_render_error": gold.reason,
                "prediction_render_status": predicted.status,
                "prediction_render_error": predicted.reason,
                "image_edit_columns": None,
                "image_normalization_columns": None,
                "image_edit_similarity": None,
                "image_match": None,
                "image_match_without_spaces": None,
                "imege_status": "not_measured",
                "imege_error_percent": None,
                "imege_score": None,
            }
            if gold.path and predicted.status != "tool_error":
                with Image.open(gold.path) as gold_image:
                    if predicted.path:
                        with Image.open(predicted.path) as pred_image:
                            scores = image_scores(gold_image, pred_image)
                    else:
                        scores = image_scores(gold_image, None)
                distance, width, match, match_no_spaces = scores
                details.update(image_edit_columns=distance, image_normalization_columns=width,
                               image_edit_similarity=100 * (1 - distance / width),
                               image_match=match, image_match_without_spaces=match_no_spaces)
            if bidm:
                details.update(imege_gold_render_status=imege_gold.status,
                               imege_gold_render_error=imege_gold.reason,
                               imege_prediction_render_status=imege_predicted.status,
                               imege_prediction_render_error=imege_predicted.reason)
                if imege_gold.status == "tool_error" or (imege_gold.path and imege_predicted.status == "tool_error"):
                    details["imege_status"] = "tool_error"
                elif not imege_gold.path:
                    details["imege_status"] = "invalid_gold"
                elif not imege_predicted.path:
                    details.update(imege_status="invalid_prediction", imege_error_percent=100.0,
                                   imege_score=0.0)
                else:
                    try:
                        error = _bidm_error(bidm, imege_gold.path, imege_predicted.path, bidm_timeout)
                    except (subprocess.SubprocessError, OSError, ValueError) as exc:
                        details.update(imege_status="bidm_failed", imege_error=str(exc))
                    else:
                        details.update(imege_status="measured", imege_error_percent=error,
                                       imege_score=round(100 - error, 2))
            return details

        return list(pool.map(score, pairs))


def _image_metrics(rendered, renderer):
    valid = [row for row in rendered if row["gold_render_status"] == "rendered"]
    judged = [row for row in valid if row["image_normalization_columns"] is not None]
    tool_failures = sum(row["gold_render_status"] == "tool_error" for row in rendered) + len(valid) - len(judged)
    result = {
        "image_status": "incomplete_tool_failure" if tool_failures else "measured" if valid else "no_valid_gold",
        "image_samples": len(valid),
        "image_scored_samples": len(judged),
        "gold_render_failures": len(rendered) - len(valid),
        "prediction_render_failures": sum(row["prediction_render_status"] != "rendered" for row in rendered),
        "prediction_render_failures_on_valid_gold": sum(row["prediction_render_status"] != "rendered" for row in valid),
        "image_tool_failures": tool_failures,
        "gold_render_status_counts": dict(Counter(row["gold_render_status"] for row in rendered)),
        "prediction_render_status_counts": dict(Counter(row["prediction_render_status"] for row in rendered)),
        "image_protocol": {
            "name": "paper §5.2 strict binary column comparison",
            "related_im2markup_commit": IM2MARKUP_COMMIT,
            "exact_match": "strict_binary",
            "pdflatex": renderer.tex_version,
            "rasterizer": renderer.rasterizer,
            "rasterizer_version": renderer.rasterizer_version,
            "dpi": IMAGE_DPI,
            "gray_threshold_inclusive": 128,
            "cropping": "bounding box of pixels darker than white",
            "height_alignment": "top for edit distance; matching heights for exact match",
            "columns_aggregation": "sum distances over sum of max(gold.width,predicted.width)",
        },
    }
    if valid and not tool_failures:
        distance = sum(row["image_edit_columns"] for row in valid)
        width = sum(row["image_normalization_columns"] for row in valid)
        result.update(image_edit_similarity=100 * (1 - distance / width),
                      image_match=100 * sum(row["image_match"] for row in valid) / len(valid),
                      image_match_without_spaces=100 * sum(row["image_match_without_spaces"]
                                                          for row in valid) / len(valid))
    return result


def _imege_metrics(rendered, renderer, executable, timeout):
    valid = [row for row in rendered if row["imege_gold_render_status"] == "rendered"]
    measured = [row["imege_score"] for row in valid if row["imege_status"] == "measured"]
    bidm_failures = sum(row["imege_status"] == "bidm_failed" for row in rendered)
    tool_failures = sum(row["imege_status"] == "tool_error" for row in rendered)
    invalid_predictions = sum(row["imege_status"] == "invalid_prediction" for row in valid)
    fixed_score = sum(measured) / len(valid) if valid and not (bidm_failures or tool_failures) else None
    return {
        "imege_status": "incomplete_tool_failure" if bidm_failures or tool_failures
                        else "measured" if valid else "no_valid_gold",
        "imege_score": fixed_score,
        "imege_error_percent": round(100 - fixed_score, 10) if fixed_score is not None else None,
        "imege_score_measured": sum(measured) / len(measured) if measured else None,
        "imege_samples": len(measured),
        "imege_valid_gold_samples": len(valid),
        "imege_measured_coverage": len(measured) / len(valid) if valid else None,
        "imege_gold_render_failures": len(rendered) - len(valid),
        "imege_prediction_render_failures": sum(
            row["imege_prediction_render_status"] != "rendered" for row in rendered
        ),
        "imege_invalid_predictions_on_valid_gold": invalid_predictions,
        "imege_bidm_failures": bidm_failures,
        "imege_render_tool_failures": tool_failures,
        "imege_protocol": {
            "score": "100 minus the rounded two-decimal BIDM error percentage",
            "aggregation": "fixed rendered-gold cohort with invalid predictions scored as zero",
            "dpi": IMEGE_DPI,
            "rasterizer": renderer.rasterizer,
            "rasterizer_version": renderer.rasterizer_version,
            "bidm_parameters": "35 31 -i 2 in each direction",
            "bidm_timeout_seconds_per_direction": timeout,
            "bidm_executable_sha256": sha256(Path(executable).read_bytes()).hexdigest(),
        },
    }


def evaluate_predictions(records, *, render=True, workers=1, bidm=None, cache_dir=None,
                         details_path=None, bidm_timeout=BIDM_TIMEOUT):
    """Score the exact input ID cohort; optionally write per-ID details."""
    if workers < 1 or bidm_timeout <= 0:
        raise ValueError("Workers and BIDM timeout must be positive")
    records = list(records)
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Prediction IDs must be unique")
    references = [row.get("tokens") or [] for row in records]
    hypotheses = [row.get("prediction_tokens") or [] for row in records]
    text_ids = [index for index, (row, ref) in enumerate(zip(records, references, strict=True))
                if ref and row.get("text_reference_status", "ok") == "ok"]
    metrics = {
        "scorer_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "samples": len(records),
        "text_reference_samples": len(text_ids),
        "bleu_4": corpus_bleu([references[i] for i in text_ids], [hypotheses[i] for i in text_ids])
        if text_ids else None,
        "bleu_4_protocol": "case-sensitive corpus BLEU-4 on supplied normalized tokens, no smoothing, 0–100",
        "termination_counts": dict(Counter(row.get("termination") or "unspecified" for row in records)),
        "image_status": "not_measured",
        "image_edit_similarity": None,
        "image_match": None,
        "image_match_without_spaces": None,
        "image_samples": 0,
        "imege_status": "not_measured",
        "imege_score": None,
        "imege_score_measured": None,
        "imege_error_percent": None,
        "imege_samples": 0,
        "imege_valid_gold_samples": 0,
    }
    rendered = [{} for _ in records]
    if render and records:
        bidm = resolve_bidm(bidm)
        with TemporaryDirectory(prefix="mi2latex-render-") as temporary:
            renderer = FormulaRenderer(cache_dir or temporary)
            rendered = _score_rendered_rows(records, renderer, workers, bidm, bidm_timeout)
            metrics.update(_image_metrics(rendered, renderer))
            if bidm:
                metrics.update(_imege_metrics(rendered, renderer, bidm, bidm_timeout))
    if details_path:
        details_path = Path(details_path)
        details_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = details_path.with_suffix(details_path.suffix + ".tmp")
        valid_text = set(text_ids)
        with temporary.open("w", encoding="utf-8") as output:
            for i, record in enumerate(records):
                ref, hyp = _content_tokens(references[i]), _content_tokens(hypotheses[i])
                row = {
                    "id": record["id"],
                    "termination": record.get("termination"),
                    "inference_status": record.get("inference_status"),
                    "text_reference_status": record.get("text_reference_status"),
                    "image_reference_status": record.get("image_reference_status"),
                    "reference_token_count": len(ref) if i in valid_text else None,
                    "prediction_token_count": len(hyp),
                    "token_match": ref == hyp if i in valid_text else None,
                    **rendered[i],
                }
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(details_path)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Inference predictions JSONL")
    parser.add_argument("--output", type=Path, help="Metrics JSON file")
    parser.add_argument("--details", type=Path, help="Per-sample results JSONL file")
    parser.add_argument("--no-render", action="store_true", help="Compute only token metrics")
    parser.add_argument("--workers", type=int, default=1, help="Number of rendering and scoring workers")
    parser.add_argument("--cache-dir", type=Path, help="Reuse successful renders across evaluations")
    parser.add_argument("--bidm", type=Path, help="Author's BIDM executable for IMEGE scoring")
    parser.add_argument("--bidm-timeout", type=int, default=BIDM_TIMEOUT,
                        help="Timeout per BIDM direction in seconds")
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    metrics = evaluate_predictions(records, render=not args.no_render, workers=args.workers,
                                   bidm=args.bidm, cache_dir=args.cache_dir, details_path=args.details,
                                   bidm_timeout=args.bidm_timeout)
    metrics["predictions_sha256"] = sha256(args.predictions.read_bytes()).hexdigest()
    report = json.dumps(metrics, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
