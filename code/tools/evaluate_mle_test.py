"""Generate test predictions for an MLE checkpoint without running the RL stage.

`runner.py run --stage predict/evaluate` evaluates the paired MLE and RL
checkpoints in one pass, so it cannot be used before `rl_best.pt` exists.
This helper loads the MLE checkpoint directly, writes the same prediction
row format as `runner.predict`, and prints the token scores.

Example (run from the project root, on the server):

    python tools/evaluate_mle_test.py \
        --checkpoint outputs/paper_bidir_scheduled/mle_best.pt \
        --data data/full --output outputs/paper_bidir_mle_eval \
        --device cuda:0

    # quick estimate on 500 random test formulas first
    python tools/evaluate_mle_test.py --limit 500 ...

Then score the frozen predictions (add --bidm for IMEGE):

    python metrics.py outputs/paper_bidir_mle_eval/mle_predictions.jsonl \
        --output outputs/paper_bidir_mle_eval/mle_metrics.json \
        --details outputs/paper_bidir_mle_eval/mle_render_details.jsonl \
        --workers 8 --bidm /path/to/bidm

The script is read-only with respect to the training run directory: it does
not call runner.setup(), so changing this file does not invalidate run.json.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import runner
from data import FormulaDataset, load_manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cuda:0 or cpu")
    parser.add_argument("--data-workers", type=int,
                        help="override the checkpoint's data loader worker count; use 0 for in-process loading")
    parser.add_argument("--limit", type=int, default=0,
                        help="use only this many random test formulas (0 = all usable)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    if args.data_workers is not None and args.data_workers < 0:
        raise SystemExit("--data-workers must be non-negative")
    device = runner.choose_device(args.device)
    model, state = runner.restore(args.checkpoint, device)
    config = {**state["config"], "device": str(device)}
    if args.data_workers is not None:
        config["data_workers"] = args.data_workers
    vocab = state["vocab"]

    dataset = FormulaDataset(args.data, "test", vocab=vocab, purpose="inference")
    if args.limit and args.limit < len(dataset):
        rng = random.Random(args.seed)
        indices = sorted(rng.sample(range(len(dataset)), args.limit))
        dataset.records = [dataset.records[index] for index in indices]

    rows = runner.predict(model, runner.batch_loader(dataset, config), device, vocab,
                          config["beam_size"], state["decode_max_steps"],
                          prefer_completed=config.get("prefer_completed", False))

    if args.limit and args.limit < len(load_manifest(args.data, "test")):
        # A quick estimate: score only the predicted rows, not the empty
        # predictions that would otherwise be added for the untouched IDs.
        merged = rows
    else:
        by_id = {row["id"]: row for row in rows}
        merged = []
        for record in load_manifest(args.data, "test"):
            predicted = by_id.get(record["id"])
            merged.append({**record,
                           "prediction_tokens": predicted["prediction_tokens"] if predicted else [],
                           "prediction": predicted["prediction"] if predicted else "",
                           "termination": predicted["termination"] if predicted else "unavailable_image"})

    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "mle_predictions.jsonl"
    runner.write_predictions(prediction_path, merged)
    scores = {**runner.text_scores(merged), "split": "test", "best_epoch": state["epoch"],
              "checkpoint_sha256": runner.sha256_file(args.checkpoint),
              "predictions_sha256": runner.sha256_file(prediction_path)}
    runner.write_json(args.output / "mle_text_scores.json", scores)
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
