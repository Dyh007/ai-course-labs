"""Prepare IM2LATEX-100K from the hosted files and their KaTeX targets."""

import argparse
import hashlib
import json
import re
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import combinations, islice
from pathlib import Path, PurePosixPath
from struct import pack

from PIL import Image, __version__ as pillow_version

from data import BUCKETS, INK_THRESHOLD, SPECIAL_TOKENS, manifest_eligibility, preprocess_image


SOURCE_URL = "https://im2markup.yuntiandeng.com/data/"
DATA_PROTOCOL_VERSION = 2
PAPER_SPLIT_COUNTS = {"train": 83_883, "val": 9_319, "test": 10_354}
PAPER_TRAIN_LIMIT = 150
SPLIT_FILES = {
    "train": "im2latex_train.lst",
    "val": "im2latex_validate.lst",
    "test": "im2latex_test.lst",
}
FILE_HASHES = {
    "im2latex_formulas.lst": "6479de37f683a13cc78c5725d13a724855ee8d213f2051212613512305a00041",
    "im2latex_formulas.norm.lst": "5f86f637c486128fae8e9f79b2aa1ce7c49af60626448267a564e8861d570c07",
    "im2latex_train.lst": "bbdccd0cafc2342ed6f2445b8c80d8d81aada1dce41e91005f28189d0318ebf3",
    "im2latex_validate.lst": "0e9598bdddb1613f7b47e57c243130d0ea49ceb844aa250624daccab4eefb36c",
    "im2latex_test.lst": "ad1e1e1487c36b9001f222bfad81b68b2dc6d8ddc9966c4238db9c28d93452b9",
    "formula_images.tar.gz": "9d00e1bb4a81c6319c4aa2f698ef120008e70f3a9db72a45d3cfffa0c9f8f286",
}


def sha256sum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_lf(path):
    with path.open("rb") as stream:
        return [line.removesuffix(b"\n") for line in stream]


def load_source_records(source, max_train_tokens):
    original = read_lf(source / "im2latex_formulas.lst")
    normalized = read_lf(source / "im2latex_formulas.norm.lst")
    if len(original) != len(normalized):
        raise ValueError("original and normalized formula line counts differ")
    records = {}
    by_image = defaultdict(list)
    for split, filename in SPLIT_FILES.items():
        records[split] = []
        for line_id, line in enumerate(read_lf(source / filename)):
            index, name, render_type = line.decode("ascii").split()
            index = int(index)
            if not 0 <= index < len(original) or re.fullmatch(r"[0-9a-zA-Z_-]+", name) is None:
                raise ValueError(f"invalid record in {filename}:{line_id + 1}")
            tokens = normalized[index].decode("utf-8").split()
            try:
                raw_formula = original[index].decode("utf-8")
                replaced = False
            except UnicodeDecodeError:
                raw_formula = original[index].decode("utf-8", errors="replace")
                replaced = True
            record = {
                "id": f"{split}:{line_id}:{name}",
                "split": split,
                "source_row": line_id,
                "formula_index": index,
                "source_image": f"{name}.png",
                "render_type": render_type,
                "original_formula": raw_formula,
                "original_decode_replaced": replaced,
                "normalized_formula": " ".join(tokens),
                "tokens": tokens,
                "image": None,
                "bucket": None,
                "overflow": None,
                "prepared_pixels_sha256": None,
                "image_status": "missing_image",
            }
            if not raw_formula.strip():
                record["label_status"] = "empty_original"
            elif not tokens:
                record["label_status"] = "empty_normalized"
            elif split == "train" and len(tokens) > max_train_tokens:
                record["label_status"] = "too_long"
            else:
                record["label_status"] = "ok"
            records[split].append(record)
            by_image[record["source_image"]].append(record)
    return records, by_image, len(original)


def matching_images(archive, by_image, allow_prefix):
    seen = set()
    try:
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                name = PurePosixPath(member.name).name
                if not member.isfile() or name not in by_image or name in seen:
                    continue
                with tar.extractfile(member) as contents:
                    yield name, contents.read()
                seen.add(name)
    except (tarfile.ReadError, EOFError) as error:
        if not allow_prefix or "unexpected end" not in str(error).lower():
            raise


def process_archive(archive, by_image, output, allow_prefix, workers):
    (output / "images").mkdir()
    members = matching_images(archive, by_image, allow_prefix)

    def prepare_member(member):
        name, png = member
        matching_rows = by_image[name]
        image_path = None
        bucket = None
        overflow = None
        pixels_hash = None
        try:
            with Image.open(BytesIO(png)) as image:
                prepared, overflow = preprocess_image(image)
        except (OSError, ValueError):
            image_status = "unreadable_or_blank_image"
        else:
            bucket = list(prepared.size)
            # A readable evaluation image can be decoded even if its label is unavailable.
            if any(row["split"] == "test" or row["label_status"] == "ok" for row in matching_rows):
                image_path = f"images/{name}"
                prepared.save(output / image_path, compress_level=1)
            digest = hashlib.sha256(pack(">II", *prepared.size))
            digest.update(prepared.tobytes())
            pixels_hash = digest.hexdigest()
            image_status = "ok"
        for row in matching_rows:
            row.update(image=image_path, bucket=bucket, overflow=overflow, image_status=image_status,
                       prepared_pixels_sha256=pixels_hash)

    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(members, workers * 16)):
            for _ in pool.map(prepare_member, batch):
                count += 1
    return count


def split_overlap(records):
    fields = {
        "source_image_filename": {split: {row["source_image"] for row in rows}
                                  for split, rows in records.items()},
        "prepared_image_pixels": {split: {row["prepared_pixels_sha256"] for row in rows
                                          if row["prepared_pixels_sha256"]}
                                  for split, rows in records.items()},
        "usable_normalized_formula": {split: {row["normalized_formula"] for row in rows
                                             if row["status"] == "ok"}
                                      for split, rows in records.items()},
    }
    return {
        f"{left}/{right}": {name: len(values[left] & values[right]) for name, values in fields.items()}
        for left, right in combinations(records, 2)
    }


def vocabulary_coverage(rows, known):
    token_count = 0
    oov_tokens = 0
    oov_rows = 0
    for row in rows:
        token_count += len(row["tokens"])
        unknown = sum(token not in known for token in row["tokens"])
        oov_tokens += unknown
        oov_rows += bool(unknown)
    return {
        "formula_tokens": token_count,
        "oov_tokens": oov_tokens,
        "oov_rows": oov_rows,
        "oov_fraction": oov_tokens / token_count if token_count else None,
    }


def finalize(records, output, allow_prefix):
    for rows in records.values():
        for row in rows:
            if row["image_status"] == "missing_image" and allow_prefix:
                row["image_status"] = "outside_archive_prefix"
            row["status"] = row["image_status"] if row["image_status"] != "ok" else row["label_status"]
            row.update(manifest_eligibility(row))
    counts = Counter(
        token for row in records["train"] if row["status"] == "ok" for token in row["tokens"]
    )
    if not counts:
        raise ValueError("no usable training formulas found")
    collisions = sorted(counts.keys() & set(SPECIAL_TOKENS))
    if collisions:
        raise ValueError(f"Source tokens conflict with reserved token IDs: {collisions}")
    vocab = [*SPECIAL_TOKENS, *sorted(counts)]
    known = set(vocab)
    (output / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    stats = {}
    for split, rows in records.items():
        usable = [row for row in rows if row["status"] == "ok"]
        exists = [row for row in rows if row["image_status"] != "outside_archive_prefix"]
        text_refs = [row for row in exists if row["text_reference_status"] == "ok"]
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as manifest:
            for row in exists:
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[split] = {
            "official_list_records": len(rows),
            "manifest_records": len(exists),
            "usable": len(usable),
            "status": dict(Counter(row["status"] for row in rows)),
            "label_status": dict(Counter(row["label_status"] for row in rows)),
            "image_status": dict(Counter(row["image_status"] for row in rows)),
            "inference_status_in_manifest": dict(Counter(row["inference_status"] for row in exists)),
            "text_reference_status_in_manifest": dict(Counter(row["text_reference_status"] for row in exists)),
            "image_reference_status_in_manifest": dict(Counter(row["image_reference_status"] for row in exists)),
            "utf8_replacement_rows": sum(row["original_decode_replaced"] for row in rows),
            "buckets": dict(Counter("x".join(map(str, row["bucket"])) for row in usable if not row["overflow"])),
            "overflow": sum(row["overflow"] for row in usable),
            "extra_rows_with_same_image": len(rows) - len({row["source_image"] for row in rows}),
            "extra_usable_rows_with_same_formula": len(usable) - len({row["normalized_formula"] for row in usable}),
            "max_usable_formula_tokens": max((len(row["tokens"]) for row in usable), default=0),
            "manifest_references_over_150_tokens": sum(len(row["tokens"]) > PAPER_TRAIN_LIMIT
                                                      for row in text_refs),
            "text_reference_vocabulary_coverage": vocabulary_coverage(text_refs, known),
            **vocabulary_coverage(usable, known),
        }
    vocabulary = {
        "paper_reported_size": 483,
        "content_tokens": len(counts),
        "minimum_training_frequency": 1,
        "order": "special tokens first, then lexical Unicode token order",
        "training_counts_by_token": {token: counts[token] for token in vocab[len(SPECIAL_TOKENS):]},
    }
    return stats, vocab, vocabulary


def prepare(source, archive, output, max_train_tokens, allow_prefix, workers=1):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {
        name: sha256sum(source / name)
        for name in FILE_HASHES
        if name != "formula_images.tar.gz"
    }
    for name, digest in hashes.items():
        if digest != FILE_HASHES[name]:
            raise ValueError(f"hosted file SHA-256 mismatch: {name}")
    archive_hash = sha256sum(archive)
    if not allow_prefix and archive_hash != FILE_HASHES["formula_images.tar.gz"]:
        raise ValueError("official image archive SHA-256 mismatch")
    records, by_image, formula_lines = load_source_records(source, max_train_tokens)
    with tempfile.TemporaryDirectory(prefix=".preprocess-", dir=output.parent) as stage:
        prepared_root = Path(stage) / "prepared"
        prepared_root.mkdir()
        images = process_archive(archive, by_image, prepared_root, allow_prefix, workers)
        stats, vocab, vocabulary = finalize(records, prepared_root, allow_prefix)
        metadata = {
            "data_protocol_version": DATA_PROTOCOL_VERSION,
            "distribution": "IM2LATEX-100K hosted raw lists and images with hosted normalized formulas",
            "source_url": SOURCE_URL,
            "paper_split_counts": PAPER_SPLIT_COUNTS,
            "file_sha256": hashes,
            "preparation_file_sha256": {
                name: sha256sum(Path(__file__).with_name(name)) for name in ("prepare_data.py", "data.py")
            },
            "archive": {
                "file": archive.name,
                "bytes": archive.stat().st_size,
                "sha256": archive_hash,
                "prefix_only": allow_prefix,
                "matched_images": images,
            },
            "formula_lines": formula_lines,
            "formula_normalization": "published im2markup KaTeX AST normalized targets, split on whitespace",
            "raw_text_decoding": "LF-only indexed lines, UTF-8 replacement. Original bytes remain in source list.",
            "pillow": pillow_version,
            "image_preprocessing": {
                "grayscale": "alpha composite on white then convert to L",
                "ink_threshold_exclusive": INK_THRESHOLD,
                "downsample": "half scale per dimension, round up, Lanczos",
                "padding": "center on white, choose smallest area fitting bucket, ties by paper order",
                "overflow": "retain native half-scale dimensions with minimum 8x8, batch singly",
                "buckets_wh": BUCKETS,
                "distinct_buckets": len(set(BUCKETS)),
                "prepared_pixels_sha256": "big-endian uint32 width and height, then grayscale row-major bytes",
                "tensor": "float32 [1,H,W], white=0, black=1",
            },
            "max_train_formula_tokens": max_train_tokens,
            "vocab_size": len(vocab),
            "special_ids": {token: i for i, token in enumerate(SPECIAL_TOKENS)},
            "vocabulary": vocabulary,
            "splits": stats,
            "cross_split_overlap": split_overlap(records),
            "deduplication": "none",
        }
        (prepared_root / "data_report.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        prepared_root.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="defaults to formula_images.tar.gz in --source")
    parser.add_argument("--archive-prefix", action="store_true", help="explicitly accept a frozen archive prefix")
    parser.add_argument("--max-train-tokens", type=int, default=PAPER_TRAIN_LIMIT)
    parser.add_argument("--workers", type=int, default=1, help="parallel image preprocessing workers")
    args = parser.parse_args()
    if args.max_train_tokens < 1 or args.workers < 1:
        parser.error("--max-train-tokens and --workers must be positive")
    archive = args.archive or args.source / "formula_images.tar.gz"
    metadata = prepare(args.source, archive, args.output, args.max_train_tokens, args.archive_prefix, args.workers)
    print(json.dumps({"splits": metadata["splits"], "vocab_size": metadata["vocab_size"]}, indent=2))


if __name__ == "__main__":
    main()
