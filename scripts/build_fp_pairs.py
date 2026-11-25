"""Build the pair list that scripts/pretrain_fingerprint.py trains on, from your training manifest.

The fingerprint CNN must treat a patch and its VAE reconstruction as the same thing (a latent-diffusion edit rewrites
the whole image through a VAE), while keeping real and generated content apart (DiffusionPrint). So every pair is a
native-resolution crop and its VAE reconstruction:

    real      crop + its reconstruction                           category real, patch anywhere
    full      crop + its reconstruction                           category gen,  patch anywhere
    edited    one crop, two pairs: patch INSIDE the mask = gen, patch OUTSIDE the mask = real
              (the background counts as real by our labeling rule, even if a latent model rewrote it)
    trad      skipped: a classic splice has no generator trace

    python scripts/build_fp_pairs.py --manifest data/train.csv --out data/fp_pairs --n 6000 --vae sd15 sdxl
    python scripts/pretrain_fingerprint.py --pairs data/fp_pairs/pairs.csv --out runs/fingerprint.pt

The generator-aware head of the trainer learns to name the generator. We only know each row's source (the manifest's
`method` column), so that is the label: a proxy, good enough to push the CNN to encode generator-specific traces.
--vae pseudo is a crude stand-in for offline smoke tests only; real training needs a real VAE (downloads its weights).
"""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aigi.data import load_mask, load_rgb, read_manifest  # noqa: E402

PATCH = 64  # the trainer's patch size


def _load_vae_module():
    spec = importlib.util.spec_from_file_location("make_vae_recon", ROOT / "scripts" / "make_vae_recon.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pseudo_recon(img: np.ndarray) -> np.ndarray:
    """Crude stand-in for a VAE round trip (soften, fresh grain, quantize). Offline smoke tests only."""
    rng = np.random.default_rng(int(img.sum()) % (2 ** 32))
    out = cv2.GaussianBlur(img, (0, 0), 0.8).astype(np.float32) + rng.normal(0, 1.0, img.shape)
    return np.clip(np.round(out / 2) * 2, 0, 255).astype(np.uint8)


def make_recon_fns(names, device):
    """One callable (RGB uint8 -> RGB uint8) per VAE name."""
    if names == ["pseudo"]:
        return [pseudo_recon]
    import torch
    from diffusers import AutoencoderKL
    mvr = _load_vae_module()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    fns = []
    for n in names:
        repo, sub = mvr.VAES[n]
        vae = AutoencoderKL.from_pretrained(repo, subfolder=sub, torch_dtype=dtype).to(device).eval()
        fns.append(lambda img, vae=vae: mvr.reconstruct(vae, img, device))
    return fns


def has_room(region: np.ndarray) -> bool:
    """True if a PATCH x PATCH window fits entirely inside the region (the trainer's rule for choosing a patch)."""
    return bool(cv2.erode(region.astype(np.uint8), np.ones((PATCH, PATCH), np.uint8)).any())


def pick_crop(img, mask, size, rng, need_both):
    """A size x size crop. With need_both, the crop must hold room for a patch inside AND outside the mask."""
    h, w = img.shape[:2]
    ys, xs = np.nonzero(mask) if mask is not None else (None, None)
    for _ in range(12 if need_both else 1):
        if need_both:
            i = rng.integers(len(ys))
            y0, x0 = ys[i] - size // 2 + rng.integers(-size // 4, size // 4 + 1), xs[i] - size // 2 + rng.integers(-size // 4, size // 4 + 1)
        else:
            y0, x0 = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
        y0, x0 = int(np.clip(y0, 0, h - size)), int(np.clip(x0, 0, w - size))
        crop_mask = mask[y0:y0 + size, x0:x0 + size] if mask is not None else None
        if not need_both or (has_room(crop_mask) and has_room(1 - crop_mask)):
            return y0, x0
    return None


def build_pairs(rows, out, n, crop, recon_fns, seed=0, shares=(0.4, 0.4, 0.2)):
    """Writes crops, reconstructions and pairs.csv into `out`. Returns the number of pairs written."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    by = {t: [r for r in rows if r["type"] == t] for t in ("real", "full", "edited")}
    for lst in by.values():
        rng.shuffle(lst)
    quota = {"real": int(n * shares[0]), "full": int(n * shares[1]), "edited": int(n * shares[2] / 2)}  # edited = 2 pairs
    pairs, skipped, k = [], 0, 0
    for typ, rows_t in by.items():
        made = 0
        for r in rows_t:
            if made >= quota[typ]:
                break
            img = load_rgb(r["path"])
            size = min(crop, img.shape[0], img.shape[1]) // 8 * 8
            if size < 128:
                skipped += 1
                continue
            mask = load_mask(r, img.shape[:2]) if typ == "edited" else None
            pos = pick_crop(img, mask, size, rng, need_both=typ == "edited")
            if pos is None:
                skipped += 1
                continue
            y0, x0 = pos
            a = np.ascontiguousarray(img[y0:y0 + size, x0:x0 + size])
            b = recon_fns[int(rng.integers(len(recon_fns)))](a)
            stem = f"{k:07d}"
            cv2.imwrite(str(out / f"{stem}_a.png"), a[..., ::-1])
            cv2.imwrite(str(out / f"{stem}_b.png"), b[..., ::-1])
            src = r.get("method") or typ
            if typ == "edited":
                cv2.imwrite(str(out / f"{stem}_m.png"), mask[y0:y0 + size, x0:x0 + size] * 255)
                pairs.append({"a": f"{stem}_a.png", "b": f"{stem}_b.png", "mask": f"{stem}_m.png", "category": "gen", "generator": src})
                pairs.append({"a": f"{stem}_a.png", "b": f"{stem}_b.png", "mask": f"{stem}_m.png", "category": "real", "generator": "real"})
            else:
                pairs.append({"a": f"{stem}_a.png", "b": f"{stem}_b.png", "mask": "",
                              "category": "real" if typ == "real" else "gen", "generator": "real" if typ == "real" else src})
            k += 1
            made += 1
        print(f"  {typ:7s} {made} of {quota[typ]} wanted")
    if skipped:
        print(f"skipped {skipped} rows (image smaller than 128 px, or no room for a patch inside and outside the mask)")
    if not pairs:
        raise SystemExit("no pairs built: the manifest needs real/full/edited rows with images of at least 128 px")
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "mask", "category", "generator"])
        w.writeheader()
        w.writerows(pairs)
    cats = {c: sum(p["category"] == c for p in pairs) for c in ("real", "gen")}
    print(f"wrote {out / 'pairs.csv'}: {len(pairs)} pairs {cats}")
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6000, help="target number of pairs")
    ap.add_argument("--crop", type=int, default=256, help="crop size in pixels (native resolution, never resized)")
    ap.add_argument("--vae", nargs="+", default=["sd15"], help="sd15 sdxl sd3 flux, or `pseudo` (offline smoke tests only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.vae == ["pseudo"]:
        print("WARNING: --vae pseudo is not a real VAE; use it only to test the pipeline")
    build_pairs(read_manifest(a.manifest), a.out, a.n, a.crop, make_recon_fns(a.vae, device), a.seed)


if __name__ == "__main__":
    main()
