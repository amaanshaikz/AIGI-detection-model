"""Shortcut audit (gate 1 of the build order): can file format, size or JPEG quality alone tell real
from fake? If yes, a detector can learn that shortcut instead of real traces ("Fake or JPEG?", 2024).

Trains a small classifier on metadata only (no pixels) with 5-fold cross-validation.
Near 0.5 AUC = good. Above ~0.65 = fix the data first (same JPEG/size handling for every class).

    python scripts/audit_bias.py data/train.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.data import read_manifest  # noqa: E402

NAMES = ["is_jpeg", "is_png", "is_webp", "log_file_size", "width", "height", "aspect", "bytes_per_pixel", "jpeg_q_proxy"]


def features(path: str) -> list:
    p = Path(path)
    with Image.open(p) as im:
        w, h = im.size
        fmt = (im.format or "").upper()
        q = np.mean(im.quantization[0]) if fmt == "JPEG" and getattr(im, "quantization", None) else 0.0
    size = p.stat().st_size
    return [fmt == "JPEG", fmt == "PNG", fmt == "WEBP", np.log(size), w, h, w / h, size / (w * h), q]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--max", type=int, default=20000, help="audit a random subset of this many rows")
    a = ap.parse_args()
    rows = read_manifest(a.manifest)
    rng = np.random.default_rng(0)
    if len(rows) > a.max:
        rows = [rows[i] for i in rng.choice(len(rows), a.max, replace=False)]
    X = np.array([features(r["path"]) for r in rows], dtype=float)
    y = np.array([r["type"] != "real" for r in rows], dtype=int)
    if y.min() == y.max():
        raise SystemExit("the manifest has only one class")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    auc = roc_auc_score(y, cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1])
    print(f"metadata-only real-vs-fake AUC: {auc:.3f}  ({len(rows)} images)")
    for i, n in enumerate(NAMES):  # which single feature leaks most
        if X[:, i].std() > 0:
            print(f"  {n:16s} single-feature AUC {max(roc_auc_score(y, X[:, i]), 1 - roc_auc_score(y, X[:, i])):.3f}")
    print("OK: no strong metadata shortcut" if auc < 0.65 else
          "WARNING: metadata predicts the label. Equalize format, JPEG quality and size across classes before training.")


if __name__ == "__main__":
    main()
