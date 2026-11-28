"""Data loading. One CSV manifest per split, paths relative to the manifest's folder.

Manifest columns:
    path   image file
    type   real | full | edited | trad
    mask   mask file (white = altered). Needed for edited and trad; ignored for real and full.
    alts   optional, ';'-separated VAE reconstructions of a real image (scripts/make_vae_recon.py)

Rules from the design doc, "Training data plan" and "Training procedure":
    - native-resolution crops, never rescaled; one crop size per batch (CropBatchSampler)
    - a crop's label comes from the pixels it contains (a crop that misses the edit is real)
    - geometric ops hit image, mask and valid map together; degradations hit the image only
"""
import csv
from collections import Counter
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .degrade import degrade, jpeg
MANIFEST_TYPES = ("real", "full", "edited", "trad")  # how a manifest row's mask is built


def read_manifest(path: str) -> list[dict]:
    root = Path(path).parent
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            assert r["type"] in MANIFEST_TYPES, f"unknown type {r['type']!r} in {path}"
            rows.append({
                "path": str(root / r["path"]),
                "type": r["type"],
                "mask": str(root / r["mask"]) if r.get("mask") else None,
                "alts": [str(root / a) for a in (r.get("alts") or "").split(";") if a],
                "method": r.get("method") or "",  # source / generation method, when the manifest has it
            })
    return rows


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., ::-1].copy()


def load_mask(row: dict, shape: tuple) -> np.ndarray:
    if row["type"] == "real":
        return np.zeros(shape, np.uint8)
    if row["type"] == "full":
        return np.ones(shape, np.uint8)
    m = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(row["mask"])
    if m.shape != shape:  # masks must match their image; nearest keeps them binary
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def soft_edge_target(mask: np.ndarray, radii=(3, 7, 15), lam: float = 0.5) -> np.ndarray:
    """EDGER's soft multi-scale boundary band: sum over radii of a Gaussian-smoothed
    morphological gradient, normalized to a peak of 1."""
    if mask.min() == mask.max():
        return np.zeros(mask.shape, np.float32)
    total = np.zeros(mask.shape, np.float32)
    for r in radii:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        band = (cv2.dilate(mask, k) - cv2.erode(mask, k)).astype(np.float32)
        total += cv2.GaussianBlur(band, (0, 0), lam * r)
    return total / (total.max() + 1e-6)


def pick_crop(mask: np.ndarray, size: int, centered: bool, align8: bool, rng) -> tuple:
    h, w = mask.shape
    if centered and mask.any():
        ys, xs = np.nonzero(mask)
        i = int(rng.integers(len(ys)))
        y0, x0 = ys[i] - size // 2, xs[i] - size // 2
    else:
        y0, x0 = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
    if align8:
        y0, x0 = y0 // 8 * 8, x0 // 8 * 8
    return int(np.clip(y0, 0, h - size)), int(np.clip(x0, 0, w - size))


class ForensicDataset(Dataset):
    """Items are requested as (index, crop_size, degradation_level) by CropBatchSampler."""

    def __init__(self, manifest: str, cfg: dict, train: bool = True):
        self.rows = read_manifest(manifest)
        self.d = cfg["data"]
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        idx, size, level = item
        row = self.rows[idx]
        rng = np.random.default_rng() if self.train else np.random.default_rng(idx)  # eval is repeatable
        path = row["path"]
        if self.train and row["alts"] and rng.uniform() < self.d["vae_alt_p"]:
            path = row["alts"][int(rng.integers(len(row["alts"])))]  # VAE-reconstructed real is still real
        img = load_rgb(path)
        mask = load_mask(row, img.shape[:2])
        valid = np.ones(img.shape[:2], np.uint8)

        # Pad (never upscale) images smaller than the crop; padded pixels are ignored by the losses.
        ph, pw = max(0, size - img.shape[0]), max(0, size - img.shape[1])
        if ph or pw:
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
            mask = np.pad(mask, ((0, ph), (0, pw)))
            valid = np.pad(valid, ((0, ph), (0, pw)))

        centered = self.train and row["type"] in ("edited", "trad") and rng.uniform() < self.d["mask_centered_crop_p"]
        align8 = rng.uniform() < self.d["jpeg_grid_align_p"]
        if self.train:
            y0, x0 = pick_crop(mask, size, centered, align8, rng)
        else:  # deterministic center crop for validation
            y0, x0 = (mask.shape[0] - size) // 2, (mask.shape[1] - size) // 2
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        img, mask, valid = img[sl], mask[sl], valid[sl]

        if self.train:  # geometric ops on everything, together
            if rng.uniform() < 0.5:
                img, mask, valid = img[:, ::-1], mask[:, ::-1], valid[:, ::-1]
            k = int(rng.integers(4))
            img, mask, valid = np.rot90(img, k), np.rot90(mask, k), np.rot90(valid, k)
        if self.train and rng.uniform() < self.d.get("format_equalize_p", 0.0):
            # Re-encode EVERY class (real and fake) as JPEG at a random quality, so "was it saved as JPEG or PNG"
            # stops predicting the label (the shortcut audit_bias.py reports on the raw files).
            img = jpeg(np.ascontiguousarray(img), float(rng.uniform(0.0, 0.4)), rng)
        img = degrade(np.ascontiguousarray(img), level, rng)  # image only; level 1 = untouched

        mask = np.ascontiguousarray(mask)
        is_fake = int((mask * valid).sum() >= self.d["min_fake_pixels"])
        return {
            "image": torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255,
            "mask": torch.from_numpy(mask).float()[None],
            "valid": torch.from_numpy(np.ascontiguousarray(valid)).float()[None],
            "edge": torch.from_numpy(soft_edge_target(mask))[None],
            "label": torch.tensor(float(is_fake)),
        }


def sample_weights(rows: list[dict], type_weights: dict | None, source_power: float = 0.5) -> list | None:
    """Per-row sampling weights that give each image type (real / full / edited / trad) its target share of the
    batches, and inside a type, soften the pull of big source datasets: a row's weight goes as
    (rows of its source in that type) ** -source_power (0 = as in the data, 1 = every source equal).
    type_weights None = sample as the data is (no weighting). Types missing from the data are dropped and the
    remaining shares renormalized."""
    if not type_weights:
        return None
    by_type, by_src = Counter(r["type"] for r in rows), Counter((r["type"], r["method"]) for r in rows)
    present = {t: float(w) for t, w in type_weights.items() if by_type.get(t) and float(w) > 0}
    total = sum(present.values())
    mass = {}  # sum of the raw weights inside each type, to scale each type to its share
    for (t, src), c in by_src.items():
        if t in present:
            mass[t] = mass.get(t, 0.0) + c * c ** -source_power
    return [present[r["type"]] / total * by_src[(r["type"], r["method"])] ** -source_power / mass[r["type"]]
            if r["type"] in present else 0.0 for r in rows]


def describe_mix(rows: list[dict], weights: list | None) -> str:
    """Expected share of each type and source in the batches, for the log."""
    w = weights or [1.0] * len(rows)
    tot = sum(w)
    by_t, by_s = Counter(), Counter()
    for r, x in zip(rows, w):
        by_t[r["type"]] += x / tot
        by_s[r["method"]] += x / tot
    return ("types " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(by_t.items())) + " | sources "
            + ", ".join(f"{k} {v:.0%}" for k, v in sorted(by_s.items())))


class CropBatchSampler(Sampler):
    """Yields batches of (index, crop_size, level): one crop size per batch (dynamic resolution),
    one degradation level per image drawn from 1..max_level (set each epoch by set_epoch)."""

    def __init__(self, n: int, batch_size: int, crop_sizes: list, curriculum: list | None = None,
                 shuffle: bool = True, seed: int = 0, weights: list | None = None):
        self.n, self.batch_size, self.crop_sizes = n, batch_size, crop_sizes
        self.curriculum = curriculum or [[0, 1]]
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        self.weights = weights  # per-row sampling weights (sample_weights); None = each row once per epoch

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def max_level(self) -> int:
        return max(level for start, level in self.curriculum if self.epoch >= start)

    def __len__(self):
        return self.n // self.batch_size

    def __iter__(self):
        r = random.Random(self.seed + self.epoch)
        if self.weights is not None:  # weighted: n draws with replacement per epoch
            order = r.choices(range(self.n), weights=self.weights, k=self.n)
        else:
            order = list(range(self.n))
            if self.shuffle:
                r.shuffle(order)
        top = self.max_level()
        for b in range(len(self)):
            size = r.choice(self.crop_sizes)
            idxs = order[b * self.batch_size:(b + 1) * self.batch_size]
            yield [(i, size, r.randint(1, top)) for i in idxs]
