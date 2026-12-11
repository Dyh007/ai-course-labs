"""Train, evaluate and use the MI2LaTeX reconstruction."""

import argparse
import errno
import hashlib
import inspect
import json
import math
import platform
import random
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import PIL
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import BOS, EOS, PAD, SPECIAL_TOKENS, BucketBatchSampler, FormulaDataset, collate_batch
from data import image_tensor, load_manifest, load_vocab
from metrics import corpus_bleu, sentence_bleu
from model import MI2LaTeX


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def write_predictions(path, rows):
    with path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    path.with_suffix(".jsonl.tmp").replace(path)


def save_checkpoint(path, payload):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def exclude_split_overlap(datasets):
    """Keep test images first, then validation images, then training images."""
    reserved = set()
    excluded = {}
    for split, dataset in reversed(tuple(datasets.items())):
        excluded[split] = [row["id"] for row in dataset.records if row["source_image"] in reserved]
        dataset.records = [row for row in dataset.records if row["source_image"] not in reserved]
        if not dataset.records:
            raise ValueError(f"No usable samples in {split} after excluding overlapping images")
        reserved.update(row["source_image"] for row in dataset.records)
    return excluded


def selected_images_sha256(data_dir, datasets):
    paths = {row["image"] for dataset in datasets.values() for row in dataset.records}
    digest = hashlib.sha256()
    for name in sorted(paths):
        digest.update(f"{name}\0{sha256_file(data_dir / name)}\n".encode())
    return digest.hexdigest()


@contextmanager
def exclusive_run(output):
    """Serialize writers to one run directory, including separate stage processes."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                raise RuntimeError(f"Another process is writing to {output}") from exc
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another process is writing to {output}") from exc
        yield


def setup(data_dir, output, config, overfit=False, *, vocabulary_path=None):
    if config.get("complete_test_manifest") and (
        "test" in config["limits"] or config.get("max_selected_tokens") is not None
    ):
        raise ValueError("A complete test manifest requires unfiltered inference")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    seed_everything(config["seed"])
    device = choose_device(config["device"])
    vocab = load_vocab(data_dir, vocabulary_path=vocabulary_path)
    splits = ("train",) if overfit else ("train", "val", "test")
    datasets = {}
    selected = {}
    selection_stats = {}
    for split in splits:
        if split == "test" and config.get("complete_test_manifest"):
            dataset = FormulaDataset(data_dir, split, vocab=vocab, purpose="inference")
        else:
            dataset = FormulaDataset(data_dir, split, vocab=vocab)
        if "max_selected_tokens" in config:
            dataset.records = [row for row in dataset.records
                               if row.get("tokens") and len(row["tokens"]) <= config["max_selected_tokens"]]
        limit = config["limits"].get(split, len(dataset))
        if overfit:
            # Short real formulas keep the diagnostic focused on memorization and the image path.
            max_tokens = config["overfit_max_tokens"]
            eligible = [row for row in dataset.records if 3 <= len(row["tokens"]) <= max_tokens]
            if len(eligible) < limit:
                raise ValueError(f"Overfit needs {limit} formulas of at most {max_tokens} tokens")
            indices = sorted(random.Random(config["seed"]).sample(range(len(eligible)), limit))
            dataset.records = [eligible[i] for i in indices]
        elif limit < len(dataset):
            indices = sorted(random.Random(config["seed"]).sample(range(len(dataset)), limit))
            dataset.records = [dataset.records[i] for i in indices]
        if not dataset.records:
            raise ValueError(f"No usable samples in {split}")
        datasets[split] = dataset
    excluded = exclude_split_overlap(datasets) if config.get("exclude_image_overlap") else {}
    if vocabulary_path is None and (overfit or "train" in config["limits"] or excluded.get("train")):
        seen = {token for row in datasets["train"].records for token in row["tokens"]}
        vocab = [*SPECIAL_TOKENS, *sorted(seen - set(SPECIAL_TOKENS))]
        for dataset in datasets.values():
            dataset.vocab = vocab
            dataset.token_to_id = {token: idx for idx, token in enumerate(vocab)}
    known = set(vocab)
    for split, dataset in datasets.items():
        selected[split] = [row["id"] for row in dataset.records]
        references = [row["tokens"] for row in dataset.records if row.get("tokens")]
        lengths = [len(tokens) for tokens in references]
        oov = Counter(token for tokens in references for token in tokens if token not in known)
        selection_stats[split] = {
            "samples": len(dataset),
            "text_references": len(references),
            "min_tokens": min(lengths, default=None),
            "median_tokens": float(np.median(lengths)) if lengths else None,
            "max_tokens": max(lengths, default=None),
            "unknown_tokens": sum(oov.values()),
            "samples_with_oov": sum(any(token in oov for token in tokens) for tokens in references),
            "oov_types": dict(oov.most_common()),
            "tokens": sum(lengths),
            "buckets": dict(Counter("x".join(map(str, row["bucket"])) for row in dataset.records)),
        }
    test_inference_ids = None
    if "test" in datasets:
        test_inference_ids = selected["test"]
        if config.get("complete_test_manifest"):
            test = load_manifest(data_dir, "test")
            selected["test"] = [row["id"] for row in test]
            inference = set(test_inference_ids)
            selection_stats["test"].update(
                manifest_rows=len(test),
                unavailable_images=len(test) - len(test_inference_ids),
                manifest_text_references=sum(bool(row.get("tokens")) for row in test),
                inference_status=dict(Counter(
                    "ok" if row["id"] in inference else row.get("inference_status", "unavailable")
                    for row in test)),
            )
    metadata = {
        "config": config,
        "selection": selected,
        "selection_stats": selection_stats,
        "data_hashes": {str(path.relative_to(data_dir)): sha256_file(path)
                        for path in sorted(data_dir.rglob("*"))
                        if path.is_file() and path.suffix in {".jsonl", ".json"}},
        "vocab": vocab,
        "effective_device": str(device),
        "test_inference_ids": test_inference_ids,
        "training_source_sha256": {
            name: sha256_file(Path(__file__).resolve().with_name(name))
            for name in ("runner.py", "model.py", "data.py", "prepare_data.py")
        },
        "bleu_source_sha256": bleu_source_sha256(),
        "framework_version": str(torch.__version__),
    }
    if config.get("protocol_version", 1) >= 2:
        max_len = config["max_decode_steps"]
        rl_max_len = config.get("rl_max_steps", max_len)
        if not all(type(value) is int and value > 0 for value in (max_len, rl_max_len)):
            raise ValueError("Decode and RL step limits must be positive integers")
        metadata.update(decode_max_steps=max_len, rl_max_steps=rl_max_len,
                        excluded_overlapping_rows=excluded,
                        selected_images_sha256=selected_images_sha256(data_dir, datasets),
                        vocab_file_sha256=sha256_file(Path(vocabulary_path)) if vocabulary_path else None)
        if not overfit:
            metadata["test_targets_over_decode_limit"] = sum(
                len(row.get("tokens") or []) + 1 > max_len for row in datasets["test"].records)
    else:
        length_source = datasets["train" if overfit else "val"]
        length_quantile = math.ceil(float(np.quantile(
            [len(row["tokens"]) + 1 for row in length_source.records],
            config["decode_length_quantile"],
        )))
        metadata.update(decode_max_steps=max(config["min_decode_steps"], length_quantile),
                        decode_length_validation_quantile=length_quantile)
    identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    if (output / "run.json").exists() and read_json(output / "run.json")["id"] != identity:
        raise ValueError("Existing output belongs to a different configuration or dataset")
    metadata.update(id=identity, source_data_dir=str(data_dir.resolve()), environment={
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    write_json(output / "run.json", metadata)
    write_json(output / "vocab.json", vocab)
    training_counts = Counter(token for row in datasets["train"].records for token in row["tokens"])
    write_json(output / "vocab_audit.json", {
        "paper_reported_size": 483,
        "effective_size": len(vocab),
        "special_token_ids": dict(zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS)))),
        "external_vocab": vocabulary_path is not None,
        "training_frequency": dict(training_counts.most_common()),
    })
    return device, vocab, datasets, metadata


def batch_loader(dataset, config, epoch=None):
    sampler = BucketBatchSampler(dataset, config["batch_size"],
                                 shuffle=epoch is not None, seed=config["seed"])
    if epoch is not None:
        sampler.set_epoch(epoch)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch,
                      num_workers=config.get("data_workers", 0),
                      pin_memory=choose_device(config["device"]).type == "cuda")


def bleu_source_sha256():
    import metrics

    names = ("_content_tokens", "_ngram_counts", "_brevity_penalty", "sentence_bleu", "corpus_bleu")
    source = "\n".join(inspect.getsource(getattr(metrics, name)) for name in names)
    return hashlib.sha256(source.encode()).hexdigest()


def build_model(vocab, config, device):
    return MI2LaTeX(len(vocab), pad_id=PAD, bos_id=BOS, eos_id=EOS,
                    **config["model"]).to(device)


def sequence_tokens(ids, vocab):
    result = []
    for index in ids:
        if index == EOS:
            break
        if index not in (PAD, BOS):
            result.append(vocab[index])
    return result


def policy_loss(log_probs, advantage):
    return -(advantage.detach() * log_probs).mean()


def teacher_forced_log_probs(model, images, labels, mask_special):
    logits = model(images, labels[:, :-1])
    return model._log_distribution(logits) if mask_special else logits.log_softmax(dim=-1)


def mle_pass(model, loader, device, clip, optimizer=None, *, mask_special=True, log_every=0):
    model.train(optimizer is not None)
    loss_sum = correct = total = batches = eos_count = eos_correct = premature_eos = 0
    clipped = 0
    grad_norms = []
    for images, labels, _ in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        log_probs = teacher_forced_log_probs(model, images, labels, mask_special)
        targets = labels[:, 1:]
        valid = targets != PAD
        count = int(valid.sum())
        if not count:
            raise ValueError("An MLE batch must contain at least one target token")
        loss = F.nll_loss(log_probs.flatten(0, 1), targets.reshape(-1),
                          ignore_index=PAD, reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("MLE loss became non-finite")
        if optimizer is not None:
            (loss / count).backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), clip, error_if_nonfinite=True))
            grad_norms.append(grad_norm)
            clipped += grad_norm > clip
            optimizer.step()
        loss_sum += float(loss.detach())
        predicted = log_probs.argmax(-1)
        eos = targets == EOS
        correct += int(((predicted == targets) & valid).sum())
        eos_count += int(eos.sum())
        eos_correct += int(((predicted == EOS) & eos).sum())
        premature_eos += int(((predicted == EOS) & valid & ~eos).sum())
        total += count
        batches += 1
        if optimizer is not None and log_every and batches % log_every == 0:
            clear_line({"phase": "mle_train", "batch": batches, "of": len(loader),
                        "loss": loss_sum / total, "token_accuracy": correct / total})
    result = {"loss": loss_sum / total, "token_accuracy": correct / total,
              "eos_token_accuracy": eos_correct / eos_count if eos_count else None,
              "premature_eos_token_rate": premature_eos / (total - eos_count) if total > eos_count else None,
              "tokens": total, "batches": batches}
    if grad_norms:
        result.update(gradient_norm_mean=float(np.mean(grad_norms)),
                      gradient_norm_max=max(grad_norms), gradient_clip_fraction=clipped / batches,
                      learning_rate=optimizer.param_groups[0]["lr"])
    return result


def reward_values(refs, predictions, vocab, *, add_one=False):
    return [sentence_bleu(ref, sequence_tokens(pred, vocab), add_one=add_one)
            for ref, pred in zip(refs, predictions, strict=True)]


def rl_pass(model, loader, device, vocab, config, max_len, optimizer):
    model.train()
    samples = config["baseline_samples"]
    chunk_size = config["baseline_chunk"]
    add_one = config.get("rl_add_one_smoothing", config.get("protocol_version", 1) < 2)
    log_every = config.get("log_every_batches", 100)
    if min(samples, chunk_size) < 1:
        raise ValueError("RL baseline sample and chunk counts must be positive")
    totals = Counter()
    for images, _, rows in loader:
        batch = len(rows)
        refs = [row["tokens"] for row in rows]
        optimizer.zero_grad(set_to_none=True)
        encoded = model.encode(images.to(device, non_blocking=True))
        main, log_probs = model.sample(encoded, max_len)
        with torch.no_grad():
            baseline = np.zeros(batch, dtype=np.float64)
            for offset in range(0, samples, chunk_size):
                repeats = min(chunk_size, samples - offset)
                predicted, _ = model.sample(encoded.repeat_interleave(repeats), max_len)
                rewards = reward_values([ref for ref in refs for _ in range(repeats)],
                                        predicted.tolist(), vocab, add_one=add_one)
                baseline += np.asarray(rewards).reshape(batch, repeats).sum(axis=1) / samples
        main_rows = main.tolist()
        rewards = np.asarray(reward_values(refs, main_rows, vocab, add_one=add_one))
        advantage = torch.as_tensor(rewards - baseline, dtype=log_probs.dtype, device=device)
        loss = policy_loss(log_probs, advantage)
        if not torch.isfinite(loss):
            raise FloatingPointError("RL loss became non-finite")
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["gradient_clip"], error_if_nonfinite=True))
        optimizer.step()
        totals.update({
            "examples": batch, "batches": 1, "loss": float(loss.detach()) * batch,
            "reward": float(rewards.sum()), "baseline": float(baseline.sum()),
            "advantage": float(advantage.sum()), "advantage_squared": float(advantage.square().sum()),
            "nonzero_rewards": int(np.count_nonzero(rewards)),
            "nonzero_advantages": int(torch.count_nonzero(advantage)),
            "gradient_norm": gradient_norm, "nonzero_gradient_batches": int(gradient_norm > 0),
            "generated_tokens": sum(len(sequence_tokens(row, vocab)) for row in main_rows),
            "truncated": sum(EOS not in row for row in main_rows),
        })
        if log_every and totals["batches"] % log_every == 0:
            clear_line({"phase": "rl_train", "batch": totals["batches"], "of": len(loader),
                        "loss": totals["loss"] / totals["examples"],
                        "reward": totals["reward"] / totals["examples"]})
    n = totals["examples"]
    avg_advantage = totals["advantage"] / n
    return {
        "examples": n, "batches": totals["batches"], "loss": totals["loss"] / n,
        "reward": totals["reward"] / n, "baseline": totals["baseline"] / n,
        "advantage_variance": max(0.0, totals["advantage_squared"] / n - avg_advantage**2),
        "gradient_norm_mean": totals["gradient_norm"] / totals["batches"],
        "nonzero_gradient_batches": totals["nonzero_gradient_batches"],
        "nonzero_reward_rate": totals["nonzero_rewards"] / n,
        "nonzero_advantage_rate": totals["nonzero_advantages"] / n,
        "output_length_mean": totals["generated_tokens"] / n,
        "truncated_rate": totals["truncated"] / n,
    }


@torch.inference_mode()
def predict(model, loader, device, vocab, beam_size, max_len, *, prefer_completed=False):
    model.eval()
    result = []
    for images, _, rows in loader:
        tokens = model.beam_search(model.encode(images.to(device, non_blocking=True)), beam_size, max_len,
                                   prefer_completed=prefer_completed)
        for row, ids in zip(rows, tokens.tolist(), strict=True):
            prediction_tokens = sequence_tokens(ids, vocab)
            result.append({
                **row,
                "prediction_tokens": prediction_tokens,
                "prediction": " ".join(prediction_tokens),
                "termination": "eos" if EOS in ids else "length_cap",
            })
    return result


def predict_split(model, loader, device, vocab, config, max_len):
    return predict(model, loader, device, vocab, config["beam_size"], max_len,
                   prefer_completed=config.get("prefer_completed", config.get("protocol_version", 1) == 2))


def text_scores(rows):
    refs = [row["tokens"] for row in rows if row.get("tokens")]
    hyps = [row["prediction_tokens"] for row in rows if row.get("tokens")]
    inferred = [row for row in rows if row["termination"] in {"eos", "length_cap"}]
    reasons = Counter(row["termination"] for row in rows)
    return {"samples": len(rows), "text_reference_samples": len(refs), "inferred_samples": len(inferred),
            "bleu4": corpus_bleu(refs, hyps) if refs else None,
            "exact_tokens_percent": 100 * sum(a == b for a, b in zip(refs, hyps)) / len(refs) if refs else None,
            "termination_counts": dict(reasons),
            "eos_rate": reasons["eos"] / len(inferred) if inferred else None,
            "truncated_rate": reasons["length_cap"] / len(inferred) if inferred else None,
            "output_length_mean": float(np.mean([len(row["prediction_tokens"]) for row in inferred]))
            if inferred else None}


def clear_line(message):
    print(json.dumps(message, allow_nan=False), flush=True)


def build_mle_scheduler(optimizer, config):
    options = config.get("mle_lr_scheduler")
    if options is None:
        return None
    factor, patience, min_lr = (options[key] for key in ("factor", "patience", "min_lr"))
    if not 0 < factor < 1 or type(patience) is not int or patience < 0:
        raise ValueError("MLE scheduler requires a factor between 0 and 1 and nonnegative integer patience")
    if not 0 < min_lr <= optimizer.param_groups[0]["lr"]:
        raise ValueError("MLE scheduler min_lr must be positive and no higher than mle_lr")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr,
        threshold=0.0, threshold_mode="abs",
    )


def train_stage(stage, model, datasets, device, vocab, config, run, output, overfit=False):
    max_len = run["decode_max_steps"]
    mask_special = config.get("protocol_version", 1) >= 2
    best_path = output / f"{stage}_best.pt"
    latest_path = output / f"{stage}_latest.pt"
    optimizer = torch.optim.Adam(model.parameters(), lr=config[f"{stage}_lr"])
    scheduler = build_mle_scheduler(optimizer, config) if stage == "mle" else None
    history = []
    best_score = -math.inf
    mle_sha = None
    if stage == "rl":
        init_path = output / "mle_best.pt"
        pretrained = torch.load(init_path, map_location=device, weights_only=True)
        if pretrained["id"] != run["id"]:
            raise ValueError("The MLE checkpoint belongs to another run")
        model.load_state_dict(pretrained["model"])
        del pretrained
        mle_sha = sha256_file(init_path)
    if latest_path.exists():
        previous = torch.load(latest_path, map_location=device, weights_only=True)
        if previous["id"] != run["id"] or previous["mle_sha256"] != mle_sha:
            raise ValueError(f"{latest_path} belongs to different data, parameters or MLE initialization")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(previous["scheduler"])
        history = previous["history"]
        best_score = max(entry["selection_score"] for entry in history)
        if history[-1]["selected"] and (
            not best_path.exists()
            or torch.load(best_path, map_location="cpu", weights_only=True)["epoch"] != history[-1]["epoch"]
        ):
            # Recover if the process stopped after saving the latest epoch.
            save_checkpoint(best_path, {key: previous[key] for key in
                                         ("id", "mle_sha256", "epoch", "model", "vocab", "config",
                                          "decode_max_steps", "selection_score")})
        write_json(output / f"{stage}_history.json", history)
        del previous
    val = batch_loader(datasets["train" if overfit else "val"], config)
    diagnostic = (validation_generation_loader(datasets["val"], config)
                  if stage == "mle" and not overfit and config.get("mle_autoregressive_diagnostic") else None)
    for epoch in range(len(history) + 1, config[f"{stage}_epochs"] + 1):
        if overfit and history and history[-1].get("diagnostic_goal_reached"):
            break
        seed_everything(config["seed"] + epoch + (10000 if stage == "rl" else 0))
        start = time.monotonic()
        train = batch_loader(datasets["train"], config, epoch=epoch)
        if stage == "mle":
            train_result = mle_pass(model, train, device, config["gradient_clip"], optimizer,
                                    mask_special=mask_special, log_every=config.get("log_every_batches", 100))
            with torch.inference_mode():
                validation = mle_pass(model, val, device, config["gradient_clip"],
                                      mask_special=mask_special)
            if scheduler is not None:
                scheduler.step(validation["loss"])
            train_result["next_learning_rate"] = optimizer.param_groups[0]["lr"]
            score = validation["token_accuracy"]
            if diagnostic is not None:
                validation["autoregressive"] = text_scores(
                    predict_split(model, diagnostic, device, vocab, config, max_len))
        else:
            train_result = rl_pass(model, train, device, vocab, config, run.get("rl_max_steps", max_len), optimizer)
            validation = text_scores(predict_split(model, val, device, vocab, config, max_len))
            score = validation["bleu4"]
        row = {"epoch": epoch, "train": train_result, "validation": validation,
               "selection_score": score, "selected": score > best_score,
               "seconds": round(time.monotonic() - start, 3)}
        if overfit and row["selected"] and score == 1.0:
            rows_before_save = predict_split(model, val, device, vocab, config, max_len)
            validation["autoregressive"] = text_scores(rows_before_save)
            row["diagnostic_goal_reached"] = (
                validation["autoregressive"]["exact_tokens_percent"] == 100.0
                and validation["autoregressive"]["eos_rate"] == 1.0
            )
            write_predictions(output / "overfit_before_reload.jsonl", rows_before_save)
        history.append(row)
        payload = {
            "id": run["id"], "mle_sha256": mle_sha, "epoch": epoch, "model": model.state_dict(),
            "vocab": vocab, "config": config, "decode_max_steps": max_len, "selection_score": score,
        }
        latest = {**payload, "optimizer": optimizer.state_dict(), "history": history}
        if scheduler is not None:
            latest["scheduler"] = scheduler.state_dict()
        save_checkpoint(latest_path, latest)
        if row["selected"]:
            best_score = score
            save_checkpoint(best_path, payload)
        write_json(output / f"{stage}_history.json", history)
    return best_path


def validation_generation_loader(dataset, config):
    limit = config.get("mle_validation_generation_samples", len(dataset))
    if limit >= len(dataset):
        return batch_loader(dataset, config)
    indices = sorted(random.Random(config["seed"]).sample(range(len(dataset)), limit))
    records = [dataset.records[i] for i in indices]
    diagnostic = FormulaDataset(dataset.data_dir, "val", vocab=dataset.vocab, manifest=records)
    return batch_loader(diagnostic, config)


def restore(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = build_model(state["vocab"], state["config"], device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def run_evaluation(stage, dataset, device, config, output, run, *, test_manifest=None):
    model, state = restore(output / f"{stage}_best.pt", device)
    if state["id"] != run["id"]:
        raise ValueError("Checkpoint and test run fingerprints differ")
    if stage == "rl" and state["mle_sha256"] != sha256_file(output / "mle_best.pt"):
        raise ValueError("The RL checkpoint did not start from the paired MLE checkpoint")
    predictions = predict_split(model, batch_loader(dataset, config), device, state["vocab"],
                                config, state["decode_max_steps"])
    if test_manifest is not None:
        by_id = {row["id"]: row for row in predictions}
        predictions = [by_id.get(row["id"], {
            **row, "prediction_tokens": [], "prediction": "", "termination": "unavailable_image",
        }) for row in test_manifest]
    else:
        predictions.sort(key=lambda item: item["source_row"])
    prediction_path = output / f"{stage}_predictions.jsonl"
    write_predictions(prediction_path, predictions)
    scores = {**text_scores(predictions), "best_epoch": state["epoch"],
              "checkpoint_sha256": sha256_file(output / f"{stage}_best.pt"),
              "predictions_sha256": sha256_file(prediction_path)}
    write_json(output / f"{stage}_text_scores.json", scores)
    clear_line({"stage": stage, "test": scores})


def load_paired_predictions(output, run, *, verify_checkpoints=False):
    predictions = {}
    references = {}
    hashes_required = run["config"].get("protocol_version", 1) >= 2
    for stage in ("mle", "rl"):
        path = output / f"{stage}_predictions.jsonl"
        rows = read_jsonl(path)
        scores_path = output / f"{stage}_text_scores.json"
        scores = read_json(scores_path) if scores_path.is_file() else {}
        fingerprint = scores.get("predictions_sha256")
        if hashes_required and not fingerprint:
            raise ValueError(f"{scores_path.name} is missing its prediction hash")
        if fingerprint and sha256_file(path) != fingerprint:
            raise ValueError(f"{path.name} does not match the evaluated predictions")
        if verify_checkpoints:
            checkpoint = output / f"{stage}_best.pt"
            if scores.get("checkpoint_sha256") and sha256_file(checkpoint) != scores["checkpoint_sha256"]:
                raise ValueError(f"{checkpoint.name} does not match the evaluated checkpoint")
        predictions[stage] = rows
        references[stage] = {row["id"]: row["tokens"] for row in rows}
        if len(references[stage]) != len(rows):
            raise ValueError(f"{path.name} contains duplicate sample IDs")
    if references["mle"] != references["rl"] or set(references["mle"]) != set(run["selection"]["test"]):
        raise ValueError("Paired predictions must share the selected test IDs and reference tokens")
    return predictions


@torch.inference_mode()
def image_to_latex(image_path, checkpoint_path, *, already_processed=False, device="cpu", trace_attention=False):
    device = choose_device(device)
    model, state = restore(Path(checkpoint_path), device)
    image = image_tensor(Path(image_path), already_processed=already_processed)
    batch = image.unsqueeze(0).to(device)
    encoded = model.encode(batch)
    config = state["config"]
    sequence = model.beam_search(encoded, config["beam_size"], state["decode_max_steps"],
                                 prefer_completed=config.get("prefer_completed", config.get("protocol_version", 1) == 2))
    ids = sequence[0].tolist()
    vocab = state["vocab"]
    tokens = sequence_tokens(ids, vocab)
    result = {"latex": " ".join(tokens), "tokens": tokens,
              "termination": "eos" if EOS in ids else "length_cap",
              "model_input_shape": list(batch.shape)}
    if trace_attention:
        count = ids.index(EOS) + 1 if EOS in ids else len(ids)
        weights = model.attention_trace(encoded, sequence[:, :count])[0].cpu()
        result["attention"] = {"tokens": [vocab[index] for index in ids[:count]],
                               "weights": weights.reshape(count, *encoded.spatial_shape),
                               "pixels": image[0]}
    return result


def probe_mle(model, dataset, device, vocab, config, output):
    sampler = batch_loader(dataset, config, epoch=0).batch_sampler
    indices = max(sampler, key=len)
    images, labels, records = collate_batch([dataset[i] for i in indices])
    images, labels = images.to(device), labels.to(device)
    results = []
    for lr in dict.fromkeys((0.1, 0.002, config["mle_lr"])):
        seed_everything(config["seed"])
        candidate = build_model(vocab, config, device)
        candidate.load_state_dict(model.state_dict())
        optimizer = torch.optim.Adam(candidate.parameters(), lr=lr)
        losses, gradients = [], []
        start = time.monotonic()
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            log_probs = teacher_forced_log_probs(candidate, images, labels,
                                                 config.get("protocol_version", 1) >= 2)
            loss = F.nll_loss(log_probs.flatten(0, 1), labels[:, 1:].reshape(-1), ignore_index=PAD)
            if not torch.isfinite(loss):
                break
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(candidate.parameters(), config["gradient_clip"])
            if not torch.isfinite(grad):
                break
            optimizer.step()
            losses.append(float(loss.detach()))
            gradients.append(float(grad))
        results.append({"lr": lr, "losses": losses, "gradient_norms_before_clip": gradients,
                        "steps_completed": len(losses), "seconds": time.monotonic() - start,
                        "image_batch_shape": list(images.shape), "target_steps": labels.size(1) - 1,
                        "sample_ids": [record["id"] for record in records]})
    write_json(output / "mle_lr_probe.json", results)
    clear_line({"mle_lr_probe": results})


def check_policy_gradient(output):
    action_logits = torch.zeros((2, 2), requires_grad=True)
    optimizer = torch.optim.SGD([action_logits], lr=0.1)
    before = action_logits.softmax(-1)[:, 0].detach().tolist()
    loss = policy_loss(action_logits.log_softmax(-1)[:, 0], torch.tensor([0.75, -0.75]))
    loss.backward()
    optimizer.step()
    after = action_logits.softmax(-1)[:, 0].detach().tolist()
    assert after[0] > before[0] and after[1] < before[1]
    write_json(output / "policy_gradient_check.json", {"before": before, "after": after,
                                                      "advantages": [0.75, -0.75]})


def score_run(run_dir, output=None, *, bidm=None, workers=1, bidm_timeout=150, text_only=False):
    from analyze import length_robustness, score_for_comparison, summarize_imege_pairs
    from metrics import check_evaluation_dependencies

    output = run_dir if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    run = read_json(run_dir / "run.json")
    if not text_only:
        bidm = check_evaluation_dependencies(
            bidm, require_bidm=run["config"].get("paper_image_evaluation", False), bidm_timeout=bidm_timeout)
    predictions = load_paired_predictions(run_dir, run, verify_checkpoints=True)
    scores, details = {}, {}
    for stage, rows in predictions.items():
        scores[stage], details[stage] = score_for_comparison(
            rows, output, stage, render=not text_only, workers=workers, bidm=bidm,
            bidm_timeout=bidm_timeout, cache_dir=output / "render_cache")
        scores[stage].update({
            "run_id": run["id"],
            "predictions_sha256": sha256_file(run_dir / f"{stage}_predictions.jsonl"),
            "checkpoint_sha256": sha256_file(run_dir / f"{stage}_best.pt"),
        })
        write_json(output / f"{stage}_metrics.json", scores[stage])
    write_json(output / "length_robustness.json", length_robustness(predictions["mle"], details))
    write_json(output / "paired_metrics.json", {
        "run_id": run["id"], "scores": scores,
        "imege_common_measured": summarize_imege_pairs(details) if bidm and not text_only else None,
    })
    return scores


def execute_run(data_dir, output, config, *, stage="both", vocabulary_path=None, lr_probe=False,
                bidm=None, image_workers=1, bidm_timeout=150):
    with exclusive_run(output):
        _execute_run(data_dir, output, config, stage=stage, vocabulary_path=vocabulary_path, lr_probe=lr_probe,
                     bidm=bidm, image_workers=image_workers, bidm_timeout=bidm_timeout)


def _execute_run(data_dir, output, config, *, stage, vocabulary_path, lr_probe,
                 bidm, image_workers, bidm_timeout):
    score_images = stage in ("both", "evaluate") and config.get("paper_image_evaluation", False)
    if score_images:
        from metrics import check_evaluation_dependencies

        bidm = check_evaluation_dependencies(bidm, require_bidm=True, bidm_timeout=bidm_timeout)
    overfit = stage == "overfit"
    device, vocab, datasets, run = setup(data_dir, output, config, overfit, vocabulary_path=vocabulary_path)
    model = build_model(vocab, config, device)
    parameters = model.parameter_counts()
    architecture = model.architecture()
    architecture.update({"parameters": parameters, "paper_reported_total": 10_870_595})
    if config.get("paper_image_evaluation"):
        reference_model = build_model([None] * 483, config, torch.device("cpu"))
        count_at_483 = reference_model.parameter_counts()["total"]
        architecture.update({
            "parameter_count_at_483": count_at_483,
            "paper_difference_at_483": 10_870_595 - count_at_483,
        })
        del reference_model
    write_json(output / "model_parameters.json", parameters)
    write_json(output / "model_architecture.json", architecture)
    clear_line({"device": str(device), "dataset": run["selection_stats"],
                "decode_max_steps": run["decode_max_steps"], "parameters": parameters["total"]})
    if lr_probe or stage == "probe":
        probe_mle(model, datasets["train"], device, vocab, config, output)
    if stage in ("mle", "both", "overfit"):
        checkpoint = train_stage("mle", model, datasets, device, vocab, config, run, output, overfit)
        if not overfit:
            pretrained, state = restore(checkpoint, device)
            rows = predict_split(pretrained, validation_generation_loader(datasets["val"], config),
                                 device, vocab, config, state["decode_max_steps"])
            write_json(output / "mle_validation_autoregressive.json", {
                "best_epoch": state["epoch"], "ids": [row["id"] for row in rows], **text_scores(rows)})
            del pretrained, state
    if stage in ("rl", "both"):
        check_policy_gradient(output)
        train_stage("rl", model, datasets, device, vocab, config, run, output)
    del model
    if stage in ("both", "evaluate", "predict"):
        test_manifest = load_manifest(data_dir, "test") if config.get("complete_test_manifest") else None
        for phase in ("mle", "rl"):
            run_evaluation(phase, datasets["test"], device, config, output, run, test_manifest=test_manifest)
    if score_images:
        score_run(output, bidm=bidm, workers=image_workers, bidm_timeout=bidm_timeout)
    if overfit:
        loader = batch_loader(datasets["train"], config)
        reloaded, state = restore(checkpoint, device)
        reloaded_rows = predict_split(reloaded, loader, device, vocab, config, run["decode_max_steps"])
        before_reload = output / "overfit_before_reload.jsonl"
        reload_equal = None
        if before_reload.is_file():
            reload_equal = read_jsonl(before_reload) == reloaded_rows
            if not reload_equal:
                raise RuntimeError("The saved overfit checkpoint changed its predictions upon reload")
        write_predictions(output / "overfit_predictions.jsonl", reloaded_rows)
        scores = {"best_epoch": state["epoch"], "checkpoint_reload_equal": reload_equal,
                  "checkpoint_sha256": sha256_file(checkpoint), **text_scores(reloaded_rows)}
        write_json(output / "overfit_scores.json", scores)
        clear_line({"overfit": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("run")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--stage", choices=("mle", "rl", "predict", "evaluate", "both", "overfit", "probe"),
                     default="both")
    fit.add_argument("--lr-probe", action="store_true")
    fit.add_argument("--mle-lr", type=float, help="override the configured MLE learning rate")
    fit.add_argument("--mle-fixed-lr", action="store_true", help="disable MLE learning rate scheduling")
    fit.add_argument("--vocab", type=Path, help="use an externally specified vocabulary JSON")
    fit.add_argument("--device", help="override the configured device, e.g. cuda:0")
    fit.add_argument("--bidm", type=Path)
    fit.add_argument("--image-workers", type=int, default=1)
    fit.add_argument("--bidm-timeout", type=int, default=150)
    scoring = commands.add_parser("score", help="score frozen predictions without training or image inference")
    scoring.add_argument("--run", type=Path, required=True)
    scoring.add_argument("--output", type=Path, help="write an independent set of scores here")
    scoring.add_argument("--bidm", type=Path)
    scoring.add_argument("--image-workers", type=int, default=1)
    scoring.add_argument("--bidm-timeout", type=int, default=150)
    scoring.add_argument("--text-only", action="store_true")
    preflight = commands.add_parser("preflight", help="check TeX, rasterizer and BIDM before a full run")
    preflight.add_argument("--bidm", type=Path)
    preflight.add_argument("--bidm-timeout", type=int, default=150)
    infer = commands.add_parser("infer")
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--already-processed", action="store_true")
    infer.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "preflight":
        from metrics import check_evaluation_dependencies

        bidm = check_evaluation_dependencies(args.bidm, require_bidm=True, bidm_timeout=args.bidm_timeout)
        clear_line({"evaluation_dependencies": "available", "bidm": str(bidm)})
        return
    if args.command == "score":
        with exclusive_run(args.output or args.run):
            score_run(args.run, args.output, bidm=args.bidm, workers=args.image_workers,
                      bidm_timeout=args.bidm_timeout, text_only=args.text_only)
        return
    if args.command == "infer":
        torch.set_num_threads(4)
        result = image_to_latex(args.image, args.checkpoint, device=args.device,
                                already_processed=args.already_processed)
        print(json.dumps({key: result[key] for key in ("latex", "tokens", "termination")}, ensure_ascii=False))
        return
    config = read_json(args.config)
    if args.mle_lr is not None:
        if not math.isfinite(args.mle_lr) or args.mle_lr <= 0:
            parser.error("--mle-lr must be finite and positive")
        config["mle_lr"] = args.mle_lr
    if args.mle_fixed_lr:
        config.pop("mle_lr_scheduler", None)
    if args.device:
        config["device"] = args.device
    execute_run(args.data, args.output, config, stage=args.stage, vocabulary_path=args.vocab,
                lr_probe=args.lr_probe, bidm=args.bidm, image_workers=args.image_workers,
                bidm_timeout=args.bidm_timeout)


if __name__ == "__main__":
    main()
