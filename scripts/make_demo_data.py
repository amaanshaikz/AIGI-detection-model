"""Builds a small SYNTHETIC benchmark so the whole pipeline can be shown working end to end,
offline, in minutes. It is a pipeline demo, NOT a real-world benchmark: no AI model makes these images.

What it simulates (classical image processing only):
  real_cam      a crop of a photo plus camera-like noise
  real_vae      a real image after a "pseudo-VAE" pass (camera noise replaced by fresh grain): a global
                rewrite that must NOT count as an edit (stands in for a latent-diffusion VAE round trip)
  full_gen      a "fully generated" image: a photo passed through a pseudo-generator that outputs smooth,
                noise-free pixels carrying a periodic decoder-like fingerprint
  edit_*        a simulated AI edit: a region is replaced ("replace") or removed by inpainting ("remove"),
                passed through the pseudo-generator and blended in. The "+vae" variants first send the
                WHOLE image through the pseudo-VAE, so the background is rewritten but stays labeled real
  trad_splice   a region pasted from another photo (resampled, different noise level)
  trad_copymove a region copied from elsewhere in the same photo

Held-out design (every split uses different SOURCE PHOTOS, so test photos are never seen in training):
  train, val     generator styles A and B
  test           other photos, same styles A and B
  test_unseen    the same other photos, and style C: a generator that never appears in training

Bias control: every image of every class is a lossless PNG of the same size, so file format cannot
give the answer away.

    python scripts/make_demo_data.py --out data/demo
    python scripts/make_demo_data.py --out data/demo --source-dir ~/my_photos     # your own photos (better)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

H, W = 128, 192  # multiples of 16, so no padding is ever needed

# period (pixels), direction (radians), amplitude (grey levels), blur applied before the pattern is added
STYLES = {
    "A": dict(period=4.0, theta=0.0, amp=2.6, smooth=0.9),
    "B": dict(period=8.0, theta=0.8, amp=2.2, smooth=0.7),
    "C": dict(period=6.0, theta=2.1, amp=2.4, smooth=1.1),  # held out: never seen in training
}
BUILTIN = {  # scikit-image sample photos, split by photo
    "train": ["astronaut", "coffee", "rocket", "camera", "grass", "gravel", "brick", "retina", "clock", "coins"],
    "val": ["moon", "cell"],
    "test": ["chelsea", "hubble_deep_field", "immunohistochemistry"],
}
# share of each split's images per method (rounded, at least 2 each)
TRAIN_MIX = {"real_cam": .26, "full_gen": .18, "edit_replace": .08, "edit_remove": .08, "edit_replace+vae": .08,
             "edit_remove+vae": .08, "trad_splice": .12, "trad_copymove": .12}
EVAL_MIX = {"real_cam": .18, "real_vae": .12, "full_gen": .16, "edit_replace": .08, "edit_remove": .08,
            "edit_replace+vae": .08, "edit_remove+vae": .08, "trad_splice": .11, "trad_copymove": .11}
TYPE_OF = {"real_cam": "real", "real_vae": "real", "full_gen": "full", "trad_splice": "trad",
           "trad_copymove": "trad", **{m: "edited" for m in TRAIN_MIX if m.startswith("edit_")}}


# ----------------------------------------------------------------------------- building blocks
def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def load_builtin() -> dict:
    from skimage import data
    return {split: {n: to_rgb(getattr(data, n)()) for n in names} for split, names in BUILTIN.items()}


def load_folder(folder: str) -> dict:
    files = sorted(p for p in Path(folder).expanduser().rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(files) < 7:
        raise SystemExit(f"need at least 7 photos in {folder}, found {len(files)}")
    out = {"train": {}, "val": {}, "test": {}}
    for i, p in enumerate(files):  # split by photo: 5 of 7 train, 1 val, 1 test
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            out["train" if i % 7 < 5 else "val" if i % 7 == 5 else "test"][p.name] = img[..., ::-1].copy()
    return out


def view(base: np.ndarray, rng) -> np.ndarray:
    """A random crop of a photo, resized to H x W (float32, 0-255)."""
    bh, bw = base.shape[:2]
    cw = max(64, min(bw, int(min(bh * W / H, bw) * rng.uniform(0.35, 0.9))))
    ch = min(bh, int(cw * H / W))
    cw = int(ch * W / H)
    y, x = rng.integers(0, bh - ch + 1), rng.integers(0, bw - cw + 1)
    crop = base[y:y + ch, x:x + cw]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    interp = cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC
    return cv2.resize(np.ascontiguousarray(crop), (W, H), interpolation=interp).astype(np.float32)


def camera(img: np.ndarray, sigma: float, rng) -> np.ndarray:
    n = rng.normal(0, 1, img.shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.6)  # slightly correlated, like real sensor noise
    return np.clip(img + sigma * n / n.std(), 0, 255)


def pseudo_gen(img: np.ndarray, style: str, rng) -> np.ndarray:
    """Smooth, noise-free output plus a periodic decoder-like fingerprint."""
    s = STYLES[style]
    out = cv2.GaussianBlur(img, (0, 0), s["smooth"]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = np.cos(s["theta"]) * xx + np.sin(s["theta"]) * yy
    k = 2 * np.pi / s["period"]
    slow = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 10)
    mod = 1 + 0.25 * np.clip(slow / (slow.std() + 1e-6), -2, 2)  # amplitude drifts slowly across the image
    for c in range(3):
        ph = rng.uniform(0, 2 * np.pi)
        out[..., c] += s["amp"] * rng.uniform(0.85, 1.15) * mod * (np.sin(k * t + ph) + 0.4 * np.sin(2 * k * t + 2 * ph))
    return np.clip(out, 0, 255)


def pseudo_vae(img: np.ndarray, rng) -> np.ndarray:
    """A global rewrite with no generator fingerprint: soften, drop camera noise, add fresh grain, quantize."""
    out = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 1.0, img.shape).astype(np.float32)
    return np.clip(np.round(out / 2) * 2, 0, 255)


def random_mask(rng) -> np.ndarray:
    """Binary mask (uint8 0/1): ellipse, rectangle or blob covering roughly 8-30% of the image."""
    area = rng.uniform(0.08, 0.30) * H * W
    cy, cx = rng.uniform(0.28, 0.72) * H, rng.uniform(0.28, 0.72) * W
    m = np.zeros((H, W), np.uint8)
    kind = rng.integers(3)
    if kind == 0:
        a = np.sqrt(area / np.pi * rng.uniform(0.6, 1.6))
        cv2.ellipse(m, (int(cx), int(cy)), (int(a), max(2, int(area / (np.pi * a)))), float(rng.uniform(0, 180)), 0, 360, 1, -1)
    elif kind == 1:
        w = np.sqrt(area * rng.uniform(0.6, 1.6))
        h = area / w
        cv2.rectangle(m, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), 1, -1)
    else:
        r = np.sqrt(area / np.pi)
        ang = np.sort(rng.uniform(0, 2 * np.pi, 9))
        rad = r * rng.uniform(0.6, 1.4, 9)
        cv2.fillPoly(m, [np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)], 1)
    return m


def blend(top: np.ndarray, bottom: np.ndarray, mask: np.ndarray, feather: float) -> np.ndarray:
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather)[..., None]
    return alpha * top + (1 - alpha) * bottom


class Maker:
    def __init__(self, bases: dict, rng):
        self.bases, self.names, self.rng = bases, sorted(bases), rng

    def photo(self) -> np.ndarray:
        return view(self.bases[self.names[self.rng.integers(len(self.names))]], self.rng)

    def real(self) -> np.ndarray:
        return camera(self.photo(), self.rng.uniform(0.8, 2.2), self.rng)

    def make(self, method: str, style: str):
        """Returns (image, mask or None, second_decode or None)."""
        r = self.rng
        if method == "real_cam":
            return self.real(), None, None
        if method == "real_vae":
            return pseudo_vae(self.real(), r), None, None
        if method == "full_gen":
            v = self.photo()  # two independent "decodes" of the same content (used for fingerprint pairs)
            return pseudo_gen(v, style, r), None, pseudo_gen(v, style, r)
        if method.startswith("edit_"):
            x = self.real()
            background = pseudo_vae(x, r) if method.endswith("+vae") else x
            mask = random_mask(r)
            if method.startswith("edit_remove"):
                fill = cv2.inpaint(x.astype(np.uint8), cv2.dilate(mask, np.ones((5, 5), np.uint8)) * 255, 3, cv2.INPAINT_TELEA)
            else:
                fill = self.photo()
            return blend(pseudo_gen(fill.astype(np.float32), style, r), background, mask, 1.5), mask, None
        x = self.real()
        mask = random_mask(r)
        if method == "trad_splice":
            donor = camera(self.photo(), r.uniform(0.8, 2.2), r)  # the donor has its own noise level
            M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-15, 15), r.uniform(0.85, 1.2))
            src = cv2.warpAffine(donor, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:  # trad_copymove
            ys, xs = np.nonzero(mask)
            M = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), r.uniform(-8, 8), r.uniform(0.92, 1.1))
            M[:, 2] += r.choice([-1, 1], 2) * r.uniform(30, 70, 2)
            src = cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return blend(src, x, mask, 0.8), mask, None


def save(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.ascontiguousarray(np.clip(np.rint(img), 0, 255).astype(np.uint8)[..., ::-1]))


def allocate(n: int, mix: dict) -> dict:
    counts = {m: max(2, round(n * share)) for m, share in mix.items()}
    return counts


# ----------------------------------------------------------------------------- split builder
def build_split(out: Path, name: str, bases: dict, styles: list, n: int, mix: dict, seed: int, pairs: list | None):
    rng = np.random.default_rng(seed)
    mk, rows = Maker(bases, rng), []
    rel = lambda p: str(p.relative_to(out))
    counts = allocate(n, mix)
    plan = [(m, i) for m, c in counts.items() for i in range(c)]
    for k, (method, i) in enumerate(plan):
        style = styles[(k // 3) % len(styles)] if method in ("full_gen",) or method.startswith("edit_") else "none"
        img, mask, second = mk.make(method, style if style != "none" else styles[0])
        stem = f"{k:04d}_{method}_{style}".replace("+", "-")
        path = out / name / f"{stem}.png"
        save(path, img)
        row = {"path": rel(path), "type": TYPE_OF[method], "mask": "", "alts": "", "method": method}
        if mask is not None:
            mpath = out / name / "masks" / f"{stem}.png"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mpath), mask * 255)
            row["mask"] = rel(mpath)
        if name == "train" and method == "real_cam":  # a VAE-reconstructed copy, labeled real (stage 0 of the plan)
            apath = out / name / "alts" / f"{stem}.png"
            alt = pseudo_vae(img.astype(np.float32), rng)
            save(apath, alt)
            row["alts"] = rel(apath)
            pairs.append({"a": row["path"], "b": row["alts"], "mask": "", "category": "real", "generator": "real"})
        if name == "train" and method == "full_gen":  # same content, same generator, different decode
            bpath = out / name / "pairs" / f"{stem}_b.png"
            save(bpath, second)
            pairs.append({"a": row["path"], "b": rel(bpath), "mask": "", "category": "gen", "generator": style})
        rows.append(row)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "type", "mask", "alts", "method"])
        w.writeheader()
        w.writerows(rows)
    return rows


def preview_sheet(out: Path, rows: list, path: Path):
    """One example per method with the mask outline in red: the 'what is in this dataset' picture."""
    seen, tiles = set(), []
    for r in rows:
        if r["method"] in seen:
            continue
        seen.add(r["method"])
        img = cv2.imread(str(out / r["path"]))
        if r["mask"]:
            m = cv2.imread(str(out / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 0, 255), 1)
        tile = np.full((H + 18, W, 3), 255, np.uint8)
        tile[18:] = img
        cv2.putText(tile, f"{r['method']} ({r['type']})", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(path), sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--source-dir", help="folder of ordinary photos (.jpg/.png), split by photo; omit to use built-in samples")
    ap.add_argument("--n-train", type=int, default=360)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-test", type=int, default=140)
    ap.add_argument("--n-unseen", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    photos = load_folder(args.source_dir) if args.source_dir else load_builtin()
    print(f"building the demo benchmark in {out}: {H}x{W} lossless PNG, "
          f"photos per split: { {k: len(v) for k, v in photos.items()} }")
    pairs = []
    plan = [("train", photos["train"], ["A", "B"], args.n_train, TRAIN_MIX),
            ("val", photos["val"], ["A", "B"], args.n_val, EVAL_MIX),
            ("test", photos["test"], ["A", "B"], args.n_test, EVAL_MIX),
            ("test_unseen", photos["test"], ["C"], args.n_unseen, EVAL_MIX)]
    all_rows = {}
    for i, (name, bases, styles, n, mix) in enumerate(plan):
        all_rows[name] = build_split(out, name, bases, styles, n, mix, args.seed + i, pairs if name == "train" else None)
        types = {t: sum(r["type"] == t for r in all_rows[name]) for t in ("real", "full", "edited", "trad")}
        print(f"  {name:12s} {len(all_rows[name]):4d} images  styles {styles}  {types}")
    with open(out / "fp_pairs.csv", "w", newline="") as f:  # for scripts/pretrain_fingerprint.py
        w = csv.DictWriter(f, fieldnames=["a", "b", "mask", "category", "generator"])
        w.writeheader()
        w.writerows(pairs)
    preview_sheet(out, all_rows["test"], out / "preview.png")
    print(f"  fp_pairs.csv {len(pairs)} pairs, preview.png written. manifests: train val test test_unseen (.csv)")


if __name__ == "__main__":
    main()
