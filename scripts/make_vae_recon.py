"""Make VAE reconstructions of real images and add them to a manifest's `alts` column.

A reconstruction keeps real content but carries the VAE's traces. It is labeled REAL, which
teaches the model that a full-image VAE pass alone is not an edit (DiffusionPrint).

    python scripts/make_vae_recon.py --manifest data/train.csv --out-dir data/vae_recon \
        --out-manifest data/train_alts.csv --vaes sd15 sdxl flux
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.data import load_rgb  # noqa: E402

# name: (Hugging Face repo, subfolder). Some repos are gated; accept their licenses first.
VAES = {
    "sd15": ("stabilityai/sd-vae-ft-mse", None),
    "sdxl": ("stabilityai/sdxl-vae", None),
    "sd3": ("stabilityai/stable-diffusion-3.5-medium", "vae"),
    "flux": ("black-forest-labs/FLUX.1-schnell", "vae"),
}


@torch.inference_mode()
def reconstruct(vae, img: np.ndarray, device) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    padded = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = torch.from_numpy(padded).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(device, vae.dtype)
    # Big images run out of memory on laptop GPUs (MPS): encode/decode them in blended tiles instead.
    if h * w > 1024 * 1024:
        vae.enable_tiling()
    else:
        vae.disable_tiling()
    y = vae.decode(vae.encode(x).latent_dist.sample()).sample  # no scaling needed for a round trip
    if device.type == "mps":
        torch.mps.empty_cache()
    y = ((y[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return y[:h, :w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--vaes", nargs="+", default=["sd15", "sdxl", "flux"], choices=list(VAES))
    ap.add_argument("--max-side", type=int, default=1024,
                    help="center-crop images larger than this (no resizing) before the VAE; 0 = full size")
    ap.add_argument("--max-real", type=int, default=0,
                    help="make copies for at most this many real images (a fixed random subset; 0 = all). Saves disk")
    args = ap.parse_args()
    from diffusers import AutoencoderKL
    import cv2

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    src_root, out_root = Path(args.manifest).parent, Path(args.out_dir)
    man_root = Path(args.out_manifest).parent
    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:  # existing alts become relative to the new manifest's folder
        r["alts"] = ";".join(os.path.relpath(src_root / a, man_root) for a in (r.get("alts") or "").split(";") if a)

    real_idx = [i for i, r in enumerate(rows) if r["type"] == "real"]
    if args.max_real and len(real_idx) > args.max_real:
        import random
        real_idx = random.Random(0).sample(real_idx, args.max_real)
    chosen = set(real_idx)
    print(f"VAE copies for {len(chosen)} real images x {len(args.vaes)} VAEs")
    for name in args.vaes:
        repo, sub = VAES[name]
        vae = AutoencoderKL.from_pretrained(repo, subfolder=sub, torch_dtype=dtype).to(device).eval()
        (out_root / name).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rows):
            if i not in chosen:
                continue
            out = out_root / name / f"{i:08d}.png"  # lossless, so only the VAE changes the pixels
            if not out.exists():
                img = load_rgb(str(src_root / r["path"]))
                if args.max_side:  # center crop, aligned to the 8x8 JPEG grid, no resampling
                    h, w = img.shape[:2]
                    y0 = max(0, (h - args.max_side) // 2) // 8 * 8
                    x0 = max(0, (w - args.max_side) // 2) // 8 * 8
                    img = img[y0:y0 + args.max_side, x0:x0 + args.max_side]
                rec = reconstruct(vae, img, device)
                cv2.imwrite(str(out), rec[..., ::-1])
            alts = [a for a in r["alts"].split(";") if a]
            alts.append(os.path.relpath(out, man_root))
            r["alts"] = ";".join(alts)
        del vae

    fields = ["path", "type", "mask", "alts", "method"]  # keep the source column: weighted sampling needs it
    with open(args.out_manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r["path"] = os.path.relpath(src_root / r["path"], man_root)
            if r.get("mask"):
                r["mask"] = os.path.relpath(src_root / r["mask"], man_root)
            w.writerow(r)
    print(f"wrote {args.out_manifest}")


if __name__ == "__main__":
    main()
