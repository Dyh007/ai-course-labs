"""Summarize the paired MI2LaTeX test predictions and training histories."""

import argparse
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from data import FormulaDataset, load_manifest
from metrics import BIDM_TIMEOUT, FormulaRenderer, evaluate_predictions
from model import positional_encoding_2d
from runner import (batch_loader, choose_device, load_paired_predictions, predict_split, read_json,
                    read_jsonl as read_rows, restore, sha256_file, text_scores, write_json,
                    write_predictions)


PAPER_BASELINES = {"INFTY": "infty", "WYGIWYS": "wygiwys", "Double Attention": "double_attention",
                   "DenseNet": "densenet"}


def join_external_predictions(references, path):
    """Align external outputs to the reference list, retaining missed predictions."""
    supplied = {}
    for row in read_rows(Path(path)):
        identifier = row.get("id")
        tokens = row.get("prediction_tokens")
        if not isinstance(identifier, str) or not identifier or identifier in supplied:
            raise ValueError(f"{path} has a missing or duplicate sample ID: {identifier!r}")
        if not isinstance(tokens, list) or not all(isinstance(token, str) and token for token in tokens):
            raise ValueError(f"{path}: {identifier} needs a normalized prediction_tokens list")
        formula = row.get("prediction", " ".join(tokens))
        if not isinstance(formula, str):
            raise ValueError(f"{path}: {identifier} has a non-string prediction")
        supplied[identifier] = {**row, "prediction": formula}
    expected = {row["id"] for row in references}
    extra = supplied.keys() - expected
    if extra:
        raise ValueError(f"{path}: {len(extra)} unknown sample IDs, e.g. {min(extra)}")
    aligned = []
    for row in references:
        found = supplied.get(row["id"], {})
        aligned.append(dict(row, prediction=found.get("prediction", ""),
                            prediction_tokens=found.get("prediction_tokens", []),
                            termination=found.get("termination", "provided" if found else "missing_prediction")))
    return aligned, supplied


def score_for_comparison(rows, output, name, **options):
    output.mkdir(parents=True, exist_ok=True)
    detail_path = output / f"{name}_render_details.jsonl"
    scores = evaluate_predictions(rows, details_path=detail_path, **options)
    write_json(output / f"{name}_metrics.json", scores)
    return scores, read_rows(detail_path)


def summarize_imege_pairs(details_by_stage):
    gold_sets = {}
    measured = {}
    for name, rows in details_by_stage.items():
        measured[name] = {r["id"]: r["imege_score"] for r in rows if r.get("imege_status") == "measured"}
        gold_sets[name] = {r["id"] for r in rows if r.get("imege_gold_render_status") == "rendered"}
    gold = set.intersection(*gold_sets.values()) if gold_sets else set()
    common = sorted(set.intersection(*(set(scores) for scores in measured.values()))) if measured else []
    return {
        "samples": len(common), "ids": common,
        "imege_valid_gold_samples": len(gold),
        "coverage": len(common) / len(gold) if gold else None,
        **{name: sum(scores[id_] for id_ in common) / len(common) if common else None
           for name, scores in measured.items()},
    }


def score_baselines(references, baseline_paths, output, **options):
    unknown = baseline_paths.keys() - PAPER_BASELINES.keys()
    if unknown:
        raise ValueError(f"Unknown paper baselines: {sorted(unknown)}")
    results, details = {}, {}
    for name, path in baseline_paths.items():
        rows, supplied = join_external_predictions(references, path)
        results[name], details[name] = score_for_comparison(rows, output, PAPER_BASELINES[name], **options)
        results[name].update(external_predictions_sha256=sha256_file(Path(path)),
                             missing_prediction_rows=len(rows) - len(supplied))
        write_json(output / f"{PAPER_BASELINES[name]}_metrics.json", results[name])
    return results, details


def length_robustness(references, detail_sets):
    """Aggregate per-image similarities in the 10-token intervals used by Figure 4."""
    bins = defaultdict(list)
    for row in references:
        if row.get("tokens"):
            bins[len(row["tokens"]) // 10 * 10].append(row["id"])
    known_length = sum(map(len, bins.values()))
    ids = {row["id"] for row in references}
    by_model = {}
    for name, details in detail_sets.items():
        if not details:
            continue
        scores = {row["id"]: row for row in details}
        if scores.keys() != ids or len(scores) != len(details):
            raise ValueError(f"{name} length comparisons require one score row per selected sample")
        by_model[name] = scores
    result = []
    for start in range(min(bins, default=0), max(bins, default=-10) + 10, 10):
        bucket = bins[start]
        models = {}
        for name, scores in by_model.items():
            rows = [scores[identifier] for identifier in bucket]
            judged = [row for row in rows if row.get("image_edit_similarity") is not None]
            values = [row["image_edit_similarity"] for row in judged]
            generated = [row for row in rows if row.get("termination") in {"eos", "length_cap"}]
            models[name] = {"image_samples": len(values),
                            "mean_image_edit_similarity": float(np.mean(values)) if values else None,
                            "prediction_render_failure_rate": sum(
                                row.get("prediction_render_status") != "rendered" for row in judged
                            ) / len(judged) if judged else None,
                            "inferred_samples": len(generated),
                            "length_cap_rate": sum(r.get("termination") == "length_cap" for r in generated)
                            / len(generated) if generated else None}
        result.append({"min_tokens": start, "max_tokens": start + 9, "samples": len(bucket),
                       "fraction": len(bucket) / known_length, "models": models})
    return result


def plot_length_robustness(bins):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    axis_density = ax.twinx()
    centers = [row["min_tokens"] + 4.5 for row in bins]
    for name in bins[0]["models"] if bins else ():
        points = [row["models"][name]["mean_image_edit_similarity"] for row in bins]
        ax.plot(centers, [np.nan if value is None else value for value in points],
                marker=".", label=name)
    axis_density.bar(centers, [100 * row["fraction"] for row in bins], width=9,
                     color="0.6", alpha=0.3, label="Test length distribution")
    ax.set(xlabel="Reference token length", ylabel="Mean image edit similarity (%)", ylim=(0, 100))
    axis_density.set_ylabel("Share of test examples (%)")
    handles, labels = ax.get_legend_handles_labels()
    density_handles, density_labels = axis_density.get_legend_handles_labels()
    ax.legend(handles + density_handles, labels + density_labels, frameon=False)
    return fig


def plot_position_encoding():
    encoding = positional_encoding_2d(512, 100, 100).numpy()
    fig = plt.figure(figsize=(8, 5), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    axis = fig.add_subplot(grid[0, :])
    for channel in (0, 127, 255, 383):
        line = encoding[channel, 0, :] if channel < 256 else encoding[channel, :, 0]
        axis.plot(line, label=f"Channel {channel + 1}")
    axis.set(xlabel="Position", ylabel="Encoding")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, ncol=4)
    first, last = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for ax, channel in ((first, 0), (last, 511)):
        image = ax.imshow(encoding[channel], interpolation="nearest")
        ax.set_title(f"Channel {channel + 1}")
        colorbar = fig.colorbar(image, ax=ax, shrink=0.85)
        if channel == 511:
            colorbar.formatter = FormatStrFormatter("%.5f")
            colorbar.update_ticks()
    return fig


def plot_attention_trace(trace, max_tokens=20):
    pixels, weights = trace["pixels"], trace["weights"].numpy()
    height, width = pixels.shape
    count = min(len(weights), max_tokens)
    selected = np.linspace(0, len(weights) - 1, count, dtype=int)
    fig, axes = plt.subplots((count + 1) // 2, 2, figsize=(9, 1.05 * ((count + 1) // 2)),
                             squeeze=False, layout="constrained")
    top_weight = weights[selected].max()
    for ax, step in zip(axes.flat, selected):
        ax.imshow(pixels, cmap="gray_r", vmin=0, vmax=1, extent=(0, width, height, 0))
        ax.imshow(weights[step], cmap="Reds", vmin=0, vmax=top_weight, interpolation="nearest",
                  alpha=0.65 * weights[step] / top_weight,
                  extent=(0, 8 * weights.shape[2], 8 * weights.shape[1], 0))
        ax.set(xlim=(0, width), ylim=(height, 0))
        ax.set_title(f"{step + 1}. {trace['tokens'][step]}", parse_math=False)
    for ax in axes.flat:
        ax.set_axis_off()
    return fig


def compare_mathpix(data_dir, mathpix_path, checkpoint, output, *, metadata_path, device="cpu",
                    frozen_rows=None, **options):
    """Evaluate both systems on rows 0 through 99 of the original test split."""
    references = sorted((row for row in load_manifest(data_dir, "test") if row["source_row"] < 100),
                        key=lambda row: row["source_row"])
    if [row["source_row"] for row in references] != list(range(100)):
        raise ValueError("The Mathpix comparison needs original test rows 0–99 in the prepared data")
    metadata_path = Path(metadata_path)
    metadata = read_json(metadata_path)
    if not isinstance(metadata.get("version"), str) or not metadata["version"].strip():
        raise ValueError("Mathpix metadata must include its service or app version")
    datetime.fromisoformat(metadata.get("captured_at", ""))
    external, supplied = join_external_predictions(references, mathpix_path)
    by_id = {row["id"]: row for row in frozen_rows or []}
    if not all(row["id"] in by_id for row in references):
        device = choose_device(device)
        model, state = restore(checkpoint, device)
        config = {**state["config"], "device": str(device)}
        dataset = FormulaDataset(data_dir, "test", vocab=state["vocab"],
                                 purpose="inference", manifest=references)
        generated = predict_split(model, batch_loader(dataset, config), device, state["vocab"],
                                  config, state["decode_max_steps"])
        by_id = {row["id"]: row for row in generated}
    generated = [by_id.get(row["id"], dict(row, prediction="", prediction_tokens=[],
                                            termination="unavailable_image")) for row in references]
    systems = {"Mathpix": external, "MI2LaTeX": generated}
    output.mkdir(parents=True, exist_ok=True)
    results, details = {}, {}
    for name, rows in systems.items():
        results[name], scored = score_for_comparison(rows, output, name.lower(), **options)
        details[name] = {row["id"]: row for row in scored}
        write_predictions(output / f"{name.lower()}_predictions.jsonl", rows)

    operators = re.compile(r"(?<!\\)\\(left|right)(?![A-Za-z])")
    counts = {
        name: dict(Counter(op for row in rows for op in operators.findall(row.get(key) or "")))
        for name, rows, key in [("Reference", references, "original_formula")]
        + [(name, rows, "prediction") for name, rows in systems.items()]
    }
    labels = {"Mathpix": "semantic_error", "MI2LaTeX": "mi2latex_semantic_error"}
    annotated = [row for row in supplied.values() if all(isinstance(row.get(key), bool) for key in labels.values())]
    differences = {}
    by_system = {name: {row["id"]: row for row in rows} for name, rows in systems.items()}
    for row in references:
        identifier = row["id"]
        mathpix = details["Mathpix"][identifier].get("image_edit_similarity")
        local = details["MI2LaTeX"][identifier].get("image_edit_similarity")
        if mathpix is not None and local is not None:
            differences[identifier] = local - mathpix
    ranked = sorted(differences, key=differences.get)
    examples = [
        {"id": identifier, "Reference": by_system["Mathpix"][identifier]["original_formula"],
         **{name: items[identifier]["prediction"] for name, items in by_system.items()}}
        for identifier in dict.fromkeys(ranked[:1] + ranked[-1:])
    ]
    summary = {"selected_test_ids": [row["id"] for row in references],
               "mi2latex_checkpoint_sha256": sha256_file(checkpoint),
               "mathpix_metadata": metadata,
               "mathpix_metadata_sha256": sha256_file(metadata_path),
               "mathpix_predictions_sha256": sha256_file(Path(mathpix_path)),
               "missing_mathpix_rows": len(references) - len(supplied),
               "metrics": results, "operator_counts": counts,
               "paired_semantic_annotations": len(annotated), "semantic_errors": {
                   name: sum(row[key] for row in annotated) if annotated else None
                   for name, key in labels.items()
               }, "examples": examples}
    write_json(output / "comparison.json", summary)
    return summary


def plot_mathpix_examples(examples, cache_dir):
    renderer = FormulaRenderer(cache_dir)
    systems = ("Reference", "Mathpix", "MI2LaTeX")
    fig, axes = plt.subplots(len(examples), len(systems), figsize=(9, 2.2 * len(examples)),
                             squeeze=False, layout="constrained")
    for row, example in zip(axes, examples, strict=True):
        images = []
        for name in systems:
            rendered = renderer.render(example[name]) if example[name].strip() else None
            if rendered is not None and rendered.path:
                with Image.open(rendered.path) as image:
                    images.append(image.convert("L"))
            else:
                images.append(None)
        max_width = max((image.width for image in images if image is not None), default=1)
        max_height = max((image.height for image in images if image is not None), default=1)
        for ax, name, image in zip(row, systems, images, strict=True):
            if image is None:
                ax.text(0.5, 0.5, "Render unavailable", transform=ax.transAxes, ha="center", va="center")
            else:
                ax.imshow(image, cmap="gray", vmin=0, vmax=255,
                          extent=(-image.width / 2, image.width / 2, image.height / 2, -image.height / 2))
            ax.set(xlim=(-max_width / 2, max_width / 2), ylim=(max_height / 2, -max_height / 2))
            ax.set_title(name)
            ax.set_axis_off()
        row[0].set_title(f"Reference\n{example['id']}", fontsize=9)
    return fig


def length_group(tokens):
    length = len(tokens or [])
    if length <= 20:
        return "short"
    if length <= 60:
        return "medium"
    return "long"


def render_summary(metrics, ids):
    selected = [metrics[identifier] for identifier in ids if identifier in metrics]
    if not selected:
        return {}
    def width(row):
        return row.get("image_normalization_columns", row.get("image_reference_columns"))

    usable = [row for row in selected if width(row)]
    columns = sum(width(row) for row in usable)
    return {
        "prediction_statuses": dict(Counter(row.get("prediction_render_status") for row in selected)),
        "gold_statuses": dict(Counter(row.get("gold_render_status") for row in selected)),
        "image_samples": len(usable),
        "image_edit_similarity": 100 * (1 - sum(row["image_edit_columns"] for row in usable) / columns)
                                 if columns else None,
    }


def paired_summary(output, data_dir, scores_output=None):
    scores_output = scores_output or output
    metadata = read_json(output / "run.json")
    train_ids = set(metadata["selection"]["train"])
    vocab_frequency = Counter(token for row in load_manifest(data_dir, "train")
                              if row["id"] in train_ids for token in row["tokens"])
    modes = load_paired_predictions(output, metadata, verify_checkpoints=True)
    summary = {}
    renders = {}
    for stage, rows in modes.items():
        groups = {
            **{group: [row for row in rows if row.get("tokens") and length_group(row["tokens"]) == group]
               for group in ("short", "medium", "long")},
            "rare": [row for row in rows if any(vocab_frequency[token] < 3 for token in row.get("tokens") or [])],
        }
        detail_path = scores_output / f"{stage}_render_details.jsonl"
        render_rows = {row["id"]: row for row in read_rows(detail_path)} if detail_path.exists() else {}
        if render_rows and set(render_rows) != {row["id"] for row in rows}:
            raise ValueError(f"{detail_path} and predictions contain different IDs")
        renders[stage] = render_rows
        report = {
            "length_ranges": {"short": "<=20", "medium": "21–60", "long": ">60"},
            "rare_group": "reference contains at least one token that occurred fewer than three times in selected training samples",
            "groups": {group: {**text_scores(items),
                               **render_summary(render_rows, [row["id"] for row in items])}
                       if items else {"samples": 0} for group, items in groups.items()},
            "common_outputs": Counter(row["prediction"] for row in rows).most_common(5),
            "examples": [],
        }
        for criterion in (
            lambda row: bool(row.get("tokens")) and row["tokens"] == row["prediction_tokens"],
            lambda row: row["tokens"] != row["prediction_tokens"] and bool(row["prediction_tokens"]),
            lambda row: not row["prediction_tokens"],
            lambda row: row["termination"] != "eos",
            lambda row: render_rows.get(row["id"], {}).get("image_match") is True
                        and row["tokens"] != row["prediction_tokens"],
        ):
            item = next((row for row in rows if criterion(row) and row not in report["examples"]), None)
            if item is not None:
                report["examples"].append(item)
        summary[stage] = report
    if all(renders.values()):
        summary["paired_imege"] = summarize_imege_pairs({stage: list(rows.values()) for stage, rows in renders.items()})
    write_json(scores_output / "analysis.json", summary)
    return modes, {stage: list(render_rows.values()) for stage, render_rows in renders.items()}


def plot_history(output, scores_output=None):
    mle = read_json(output / "mle_history.json")
    rl = read_json(output / "rl_history.json")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    me, re = [x["epoch"] for x in mle], [x["epoch"] for x in rl]
    palette = ("#225382", "#b35330")

    def curve(ax, epochs, values, label, color):
        ax.plot(epochs, values, marker=".", label=label, color=color)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)

    for color, split in zip(palette, ("train", "validation"), strict=True):
        curve(axes[0, 0], me, [x[split]["loss"] for x in mle], split, color)
        curve(axes[0, 1], me, [100*x[split]["token_accuracy"] for x in mle], split, color)
    axes[0, 0].set_title("MLE cross-entropy")
    axes[0, 1].set_title("MLE token accuracy (%)")
    for color, key in zip(palette, ("reward", "baseline"), strict=True):
        curve(axes[1, 0], re, [x["train"][key] for x in rl], key, color)
    axes[1, 0].set_title("RL sentence BLEU")
    curve(axes[1, 1], re, [x["validation"]["bleu4"] for x in rl], "validation", palette[0])
    mle_autoregressive = output / "mle_validation_autoregressive.json"
    if mle_autoregressive.exists():
        diagnostic = read_json(mle_autoregressive)
        axes[1, 1].axhline(diagnostic["bleu4"], color=palette[1], linestyle="--",
                          label=f"MLE diagnostic (n={diagnostic['samples']})")
    axes[1, 1].set_title("RL autoregressive BLEU-4")
    for ax in axes.flat:
        ax.legend(loc="best", frameon=False, fontsize=9)
    fig.savefig((scores_output or output) / "training_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--scores-output", type=Path, help="write analysis into a separate score directory")
    parser.add_argument("--baseline", action="append", nargs=2, default=[], metavar=("NAME", "JSONL"))
    parser.add_argument("--mathpix-predictions", type=Path)
    parser.add_argument("--mathpix-metadata", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bidm", type=Path)
    parser.add_argument("--bidm-timeout", type=int, default=BIDM_TIMEOUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--require-bidm", action="store_true")
    args = parser.parse_args()
    if bool(args.mathpix_predictions) != bool(args.mathpix_metadata):
        parser.error("Provide --mathpix-predictions and --mathpix-metadata together")
    directory = args.scores_output or args.output
    directory.mkdir(parents=True, exist_ok=True)
    run = read_json(args.output / "run.json")
    expected = run.get("data_hashes", {}).get("test.jsonl")
    if expected and sha256_file(args.data / "test.jsonl") != expected:
        raise ValueError("The requested analysis data uses a different test manifest")
    modes, details = paired_summary(args.output, args.data, directory)
    plot_history(args.output, directory)
    bidm = None
    if not args.no_render and (args.baseline or args.mathpix_predictions):
        from metrics import check_evaluation_dependencies

        bidm = check_evaluation_dependencies(
            args.bidm, require_bidm=args.require_bidm or run["config"].get("paper_image_evaluation", False),
            bidm_timeout=args.bidm_timeout)
    options = dict(render=not args.no_render, workers=args.workers, bidm=bidm,
                   bidm_timeout=args.bidm_timeout, cache_dir=directory / "render_cache")
    if args.baseline:
        comparison = directory / "paper_baselines"
        results = {}
        for stage, rows in modes.items():
            results[stage], details[stage] = score_for_comparison(rows, comparison, stage, **options)
        external, external_details = score_baselines(modes["mle"], dict(args.baseline), comparison, **options)
        details.update(external_details)
        write_json(comparison / "comparison.json", {
            "run_id": run["id"], "metrics": {**results, **external},
            "imege_common_measured": summarize_imege_pairs(details) if bidm else None,
        })
    bins = length_robustness(modes["mle"], details)
    write_json(directory / "length_robustness.json", bins)
    figure = plot_length_robustness(bins)
    figure.savefig(directory / "length_robustness.png", dpi=180)
    plt.close(figure)
    if args.mathpix_predictions:
        output = directory / "mathpix_first_100"
        summary = compare_mathpix(args.data, args.mathpix_predictions, args.output / "rl_best.pt",
                                  output, metadata_path=args.mathpix_metadata, device=args.device,
                                  frozen_rows=modes["rl"], **options)
        if summary["examples"]:
            figure = plot_mathpix_examples(summary["examples"], options["cache_dir"])
            figure.savefig(output / "examples.png", dpi=180)
            plt.close(figure)


if __name__ == "__main__":
    main()
