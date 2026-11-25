"""Run the model on images: prints one JSON line per image and writes binary mask PNGs.

    python scripts/infer.py --ckpt runs/main/best.pt --thresholds runs/main/thresholds.json \
        --out out/ photo1.jpg photo2.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.data import load_rgb  # noqa: E402
from aigi.infer import decide, load_model, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)
    thresholds = json.loads(Path(args.thresholds).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in args.images:
        result = decide(predict(model, load_rgb(path), cfg, device), thresholds)
        mask_path = out_dir / (Path(path).stem + "_mask.png")
        cv2.imwrite(str(mask_path), result["mask"] * 255)
        print(json.dumps({"image": path, "fake": result["fake"], "score": round(result["score"], 4),
                          "mask": str(mask_path)}))


if __name__ == "__main__":
    main()
