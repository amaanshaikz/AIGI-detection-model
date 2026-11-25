"""Stage 4: choose thresholds on HELD-OUT generators/editors, or evaluate with fixed thresholds.

    # pick thresholds (writes thresholds.json next to the checkpoint)
    python scripts/calibrate.py --ckpt runs/main/best.pt --manifest data/val_heldout.csv
    # robustness sweep: evaluate at a degradation level with the saved thresholds
    python scripts/calibrate.py --ckpt runs/main/best.pt --manifest data/test.csv \
        --thresholds runs/main/thresholds.json --level 3

Detection threshold maximizes balanced accuracy (ISPL tuned theirs this way for SAFE audio);
mask threshold maximizes mean F1 over partial edits (EDGER picks its threshold on validation).
Do not calibrate on noisy change-detection masks (mask-free editors).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.data import load_mask, load_rgb, read_manifest  # noqa: E402
from aigi.degrade import degrade  # noqa: E402
from aigi.infer import load_model, predict  # noqa: E402


def balanced_acc(scores, labels, thr):
    pred = scores >= thr
    tpr = (pred & (labels == 1)).sum() / max(1, (labels == 1).sum())
    tnr = (~pred & (labels == 0)).sum() / max(1, (labels == 0).sum())
    return (tpr + tnr) / 2


def mask_f1(prob, gt, thr):
    pred = prob >= thr
    tp = (pred & gt).sum()
    return 2 * tp / (pred.sum() + gt.sum() + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--thresholds", help="evaluate with these instead of choosing new ones")
    ap.add_argument("--level", type=int, default=1, help="degradation level 1-4 applied before inference")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)

    scores, labels, partial = [], [], []
    for i, row in enumerate(read_manifest(args.manifest)):
        img = load_rgb(row["path"])
        gt = load_mask(row, img.shape[:2]).astype(bool)
        if args.level > 1:
            img = degrade(img, args.level, np.random.default_rng(i))
        pred = predict(model, img, cfg, device)
        scores.append(pred["score"])
        labels.append(int(row["type"] != "real"))
        if row["type"] in ("edited", "trad"):
            partial.append((pred["mask"], gt))
    scores, labels = np.array(scores), np.array(labels)

    grid = np.linspace(0.01, 0.99, 99)
    if args.thresholds:
        th = json.loads(Path(args.thresholds).read_text())
    else:
        th = {"det": float(grid[np.argmax([balanced_acc(scores, labels, t) for t in grid])]),
              "mask": float(grid[np.argmax([np.mean([mask_f1(p, g, t) for p, g in partial]) for t in grid])])
              if partial else 0.5}

    report = {
        "level": args.level,
        "auc": float(roc_auc_score(labels, scores)) if 0 < labels.sum() < len(labels) else None,
        "balanced_acc": float(balanced_acc(scores, labels, th["det"])),
        "partial_edit_mean_f1": float(np.mean([mask_f1(p, g, th["mask"]) for p, g in partial])) if partial else None,
        "thresholds": th,
    }
    print(json.dumps(report, indent=2))
    if not args.thresholds:
        out = Path(args.ckpt).parent / "thresholds.json"
        out.write_text(json.dumps(th, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
