"""Image preprocessing, manifest eligibility and bucketed IM2LATEX-100K batches."""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD, BOS, EOS, UNK = range(len(SPECIAL_TOKENS))
BUCKETS = (
    (320, 40), (360, 60), (360, 50), (200, 50), (280, 50),
    (240, 40), (360, 100), (500, 100), (320, 50), (280, 40),
    (200, 40), (400, 160), (600, 100), (400, 50), (160, 40),
    (800, 100), (240, 50), (120, 50), (360, 40), (500, 200),
)
BUCKETS_BY_AREA = tuple(sorted(BUCKETS, key=lambda size: size[0] * size[1]))
INK_THRESHOLD = 250


def grayscale_on_white(image):
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")


def crop_formula(image):
    if image.mode == "P":
        palette_row = Image.frombytes("P", (256, 1), bytes(range(256)))
        palette_row.putpalette(image.palette)
        if "transparency" in image.info:
            palette_row.info["transparency"] = image.info["transparency"]
        grayscale = list(grayscale_on_white(palette_row).tobytes())
    else:
        image = grayscale_on_white(image)
        grayscale = list(range(256))
    mask = image.point([255 if value < INK_THRESHOLD else 0 for value in grayscale], mode="L")
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("image contains no pixels below the ink threshold")
    cropped = image.crop(bounds)
    return cropped.point(grayscale, mode="L") if cropped.mode == "P" else cropped


def preprocess_image(image):
    """Return a grayscale, half-scale, padded image and whether it overflows."""
    cropped = crop_formula(image)
    width = (cropped.width + 1) // 2
    height = (cropped.height + 1) // 2
    resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
    bucket = next(
        (size for size in BUCKETS_BY_AREA if size[0] >= width and size[1] >= height),
        None,
    )
    overflow = bucket is None
    if overflow:
        bucket = (max(8, width), max(8, height))
    canvas = Image.new("L", bucket, color=255)
    canvas.paste(resized, ((bucket[0] - width) // 2, (bucket[1] - height) // 2))
    return canvas, overflow


def image_tensor(path, already_processed=False):
    """Read image pixels as float32 [1, H, W], with white=0 and black=1."""
    with Image.open(path) as source:
        image = source.convert("L") if already_processed else preprocess_image(source)[0]
        pixels = np.asarray(image, dtype=np.float32)
    return torch.from_numpy((255.0 - pixels) / 255.0).unsqueeze(0)


def manifest_eligibility(record):
    """Classify model input and the two kinds of references independently."""
    image_status = record["image_status"]
    if image_status == "ok" and not record["image"]:
        image_status = "image_not_prepared"

    original = record["original_formula"]
    if not original.strip():
        image_reference_status = "empty_original"
    elif record["original_decode_replaced"]:
        image_reference_status = "invalid_original_utf8"
    else:
        image_reference_status = "ok"

    return {
        "inference_status": image_status,
        "text_reference_status": "ok" if record["tokens"] else "empty_normalized",
        "image_reference_status": image_reference_status,
    }


def load_manifest(data_dir, split):
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split: {split}")
    path = Path(data_dir) / f"{split}.jsonl"
    with path.open(encoding="utf-8") as manifest:
        records = [json.loads(line) for line in manifest]
    if len({row["id"] for row in records}) != len(records):
        raise ValueError(f"Duplicate sample IDs in {path}")
    for record in records:
        if "inference_status" not in record:
            # The prior layout omitted prepared images for rows with unusable labels.
            record.update(manifest_eligibility(record))
    return records


def load_vocab(data_dir, *, vocabulary_path=None):
    path = Path(vocabulary_path) if vocabulary_path is not None else Path(data_dir) / "vocab.json"
    vocab = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(vocab, list) or not all(isinstance(token, str) and token for token in vocab)
            or tuple(vocab[:len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS or len(set(vocab)) != len(vocab)):
        raise ValueError(f"{path} must contain unique tokens with the standard special token IDs")
    return vocab


class FormulaDataset(Dataset):
    def __init__(self, data_dir, split, vocab=None, *, purpose="supervised", manifest=None):
        self.data_dir = Path(data_dir)
        if purpose not in ("supervised", "inference"):
            raise ValueError(f"Unknown dataset purpose: {purpose}")
        manifest = load_manifest(data_dir, split) if manifest is None else manifest
        status_key = "status" if purpose == "supervised" else "inference_status"
        self.records = [record for record in manifest if record[status_key] == "ok"]
        self.vocab = load_vocab(data_dir) if vocab is None else vocab
        self.token_to_id = {token: index for index, token in enumerate(self.vocab)}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = image_tensor(self.data_dir / record["image"], already_processed=True)
        tokens = [self.token_to_id.get(token, UNK) for token in record["tokens"]]
        return image, tokens, record


class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=False, seed=0):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.buckets = defaultdict(list)
        self.overflow = []
        for index, record in enumerate(dataset.records):
            if record.get("overflow", False):
                self.overflow.append([index])
            else:
                self.buckets[tuple(record["bucket"])].append(index)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches = list(self.overflow)
        for bucket_indices in self.buckets.values():
            indices = list(bucket_indices)
            if self.shuffle:
                rng.shuffle(indices)
            batches.extend(
                indices[start:start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            )
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.overflow) + sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.buckets.values()
        )


def collate_batch(samples):
    images, tokens, records = zip(*samples)
    labels = torch.full((len(samples), max(map(len, tokens)) + 2), PAD, dtype=torch.long)
    for row, sequence in enumerate(tokens):
        labels[row, :len(sequence) + 2] = torch.tensor([BOS, *sequence, EOS])
    return torch.stack(images), labels, list(records)
