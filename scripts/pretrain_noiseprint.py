"""Train the camera noise-print CNN (Noiseprint-style) on real photos, then freeze it.

The CNN turns an image into a 1-channel noise residual. It is trained so that patches from the SAME camera land close
together and patches from DIFFERENT cameras land apart, which makes the residual carry camera and processing traces
(sensor noise, demosaicing, JPEG) and drop scene content. A splice or a regenerated region breaks that pattern.

    python scripts/pretrain_noiseprint.py --manifest data/train.csv --out runs/noiseprint.pt

What "same camera" means (--labels):
  exif     group the manifest's REAL photos by EXIF Make + Model. Needs photos that kept their EXIF (many web datasets
           strip it; the Hugging Face exports of build_manifest.py keep the original bytes, so whatever the source had).
  folders  --camera-dirs DIR, one sub-folder per camera model (Dresden, VISION, RAISE, your own phones ...).
  image    no camera labels: two patches from the SAME photo are a positive, patches from different photos are
           negatives. Weaker (different photos can share a camera) but needs nothing.
  auto     (default) exif if it finds at least --min-cameras cameras with --min-images photos each, else image.

Camera-labeled data is what makes this CNN good. See the README for where to get it. Alternatively skip training and
convert the published Noiseprint weights with scripts/convert_noiseprint.py (non-profit license).

After training it prints retrieval accuracy on HELD-OUT cameras (or photos): the share of patches whose nearest
neighbour comes from the same group. A random CNN scores about the chance level printed next to it.
"""
import argparse
import itertools
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.data import read_manifest  # noqa: E402
from aigi.forensic import DnCNN  # noqa: E402
from aigi.losses import supcon  # noqa: E402

PATCH = 64
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------------- finding the groups
def image_size(path):
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def exif_camera(path):
    """'Make Model' from EXIF, or None."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
        make, model = str(exif.get(0x010F, "")).strip(), str(exif.get(0x0110, "")).strip()
        name = (model if model.startswith(make) else f"{make} {model}").strip()
        return name or None
    except Exception:
        return None


def scan(paths_by_label, min_images):
    return {k: v for k, v in paths_by_label.items() if len(v) >= min_images}


def groups_from_exif(manifest):
    by = {}
    for r in read_manifest(manifest):
        if r["type"] != "real":
            continue
        size = image_size(r["path"])
        cam = exif_camera(r["path"]) if size and min(size) >= PATCH else None
        if cam:
            by.setdefault(cam, []).append(r["path"])
    return by


def groups_from_folders(root):
    by = {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        files = [str(f) for f in d.rglob("*") if f.suffix.lower() in IMG_EXT]
        by[d.name] = [f for f in files if (image_size(f) or (0, 0))[0] >= PATCH and min(image_size(f)) >= PATCH]
    return by


def groups_from_images(manifest):
    return {r["path"]: [r["path"]] for r in read_manifest(manifest)
            if r["type"] == "real" and (image_size(r["path"]) or (0, 0)) >= (PATCH, PATCH)
            and min(image_size(r["path"])) >= PATCH}


# ----------------------------------------------------------------------------- batches
class Batches(IterableDataset):
    """Endless batches of G groups x M patches. A group is a camera (several photos) or a single photo."""

    def __init__(self, groups, G, M, seed):
        self.groups, self.names, self.G, self.M, self.seed = groups, sorted(groups), G, M, seed
        self.index = {n: i for i, n in enumerate(self.names)}  # global group id: stable across batches

    def patch(self, path, rng):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        y, x = rng.randint(0, h - PATCH), rng.randint(0, w - PATCH)
        p = img[y:y + PATCH, x:x + PATCH, ::-1]
        return torch.from_numpy(np.ascontiguousarray(p)).permute(2, 0, 1).float() / 255

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0))
        while True:
            names = rng.sample(self.names, min(self.G, len(self.names)))
            xs, ys = [], []
            for name in names:
                gi, files = self.index[name], self.groups[name]
                for _ in range(self.M):
                    xs.append(self.patch(rng.choice(files), rng))  # one photo per patch; a single-photo group repeats it
                    ys.append(gi)
            yield torch.stack(xs), torch.tensor(ys)


class Head(nn.Module):
    """Reads the 1-channel residual and says which group the patch belongs to (as an embedding)."""

    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(inplace=True))
        self.norm = nn.BatchNorm1d(256)  # centers the pooled statistics across the batch, so small differences count
        self.fc = nn.Linear(256, 128)

    def forward(self, r):
        f = self.convs(r)
        return self.fc(self.norm(torch.cat([f.mean((2, 3)), f.std((2, 3))], dim=1)))


def retrieval_accuracy(z, y):
    """Share of patches whose nearest other patch (cosine) has the same label."""
    z = F.normalize(z, dim=1)
    sim = z @ z.t()
    sim.fill_diagonal_(-2)
    return (y[sim.argmax(1)] == y).float().mean().item()


@torch.no_grad()
def evaluate(backbone, head, groups, G, M, batches, device):
    backbone.eval(), head.eval()
    accs = []
    for _, (x, y) in zip(range(batches), DataLoader(Batches(groups, G, M, 999), batch_size=None)):
        accs.append(retrieval_accuracy(head(backbone(x.to(device))), y.to(device)))
    backbone.train(), head.train()
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="training manifest: its REAL rows are used (for exif / image labels)")
    ap.add_argument("--camera-dirs", help="folder with one sub-folder per camera model (for --labels folders)")
    ap.add_argument("--labels", default="auto", choices=["auto", "exif", "folders", "image"])
    ap.add_argument("--out", default="runs/noiseprint.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--groups", type=int, default=8, help="cameras (or photos) per batch")
    ap.add_argument("--per-group", type=int, default=4, help="patches per camera (or photo) per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--cls-weight", type=float, default=0.5,
                    help="weight of an auxiliary camera-classification loss (exif/folders labels only); speeds learning up")
    ap.add_argument("--min-cameras", type=int, default=4)
    ap.add_argument("--min-images", type=int, default=8, help="photos a camera needs to be used")
    ap.add_argument("--width", type=int, default=64, help="DnCNN width (must match model.forensic_width)")
    ap.add_argument("--depth", type=int, default=17, help="DnCNN depth (must match model.forensic_depth)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mode, groups = a.labels, None
    if mode in ("auto", "exif"):
        if not a.manifest:
            raise SystemExit("--manifest is required for exif / auto / image labels")
        by = scan(groups_from_exif(a.manifest), a.min_images)
        print(f"EXIF: {len(by)} camera models with at least {a.min_images} photos "
              f"({sum(len(v) for v in by.values())} photos)")
        if len(by) >= a.min_cameras:
            mode, groups = "exif", by
        elif mode == "exif":
            raise SystemExit(f"only {len(by)} camera models found, need {a.min_cameras}. Many datasets strip EXIF. "
                             f"Use --labels folders with camera-labeled data (see the README), or --labels image.")
        else:
            print("WARNING: too few camera models in the EXIF; falling back to --labels image (weaker)")
            mode = "image"
    if mode == "folders":
        if not a.camera_dirs:
            raise SystemExit("--camera-dirs is required for --labels folders")
        groups = scan(groups_from_folders(a.camera_dirs), a.min_images)
        if len(groups) < a.min_cameras:
            raise SystemExit(f"only {len(groups)} camera folders with >= {a.min_images} images; need {a.min_cameras}")
    if mode == "image":
        if not a.manifest:
            raise SystemExit("--manifest is required for --labels image")
        groups = groups_from_images(a.manifest)
        if len(groups) < 2 * a.groups:
            raise SystemExit(f"only {len(groups)} real photos of at least {PATCH}px; need at least {2 * a.groups}")
    per = a.per_group
    names = sorted(groups)
    random.Random(a.seed).shuffle(names)
    n_val = max(2, len(names) // 5) if len(names) >= 6 else 0  # at least 2: retrieval needs two groups
    val_groups = {k: groups[k] for k in names[:n_val]}
    train_groups = {k: groups[k] for k in names[n_val:]}
    G = min(a.groups, len(train_groups))
    B = G * per
    print(f"labels: {mode}; {len(train_groups)} training groups, {len(val_groups)} held out; batch {B} "
          f"({G} groups x {per} patches); chance retrieval accuracy {(per - 1) / (B - 1):.2f}")

    backbone = DnCNN(out_channels=1, width=a.width, depth=a.depth).to(device).train()
    head = Head().to(device)
    cls_w = a.cls_weight if mode != "image" else 0.0  # in image mode every photo is its own "camera": no classifier
    cls_head = nn.Linear(128, len(train_groups)).to(device)
    params = list(backbone.parameters()) + list(head.parameters()) + list(cls_head.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    unit = "cameras" if mode != "image" else "photos"
    Gv = min(a.groups, len(val_groups)) if val_groups else 0
    if val_groups:
        print(f"held-out {unit} BEFORE training (random network): retrieval accuracy "
              f"{evaluate(backbone, head, val_groups, Gv, per, 20, device):.2f} (chance {(per - 1) / (Gv * per - 1):.2f})")
    loader = DataLoader(Batches(train_groups, G, per, a.seed), batch_size=None, num_workers=a.workers,
                        persistent_workers=a.workers > 0)
    window = []
    for step, (x, y) in enumerate(itertools.islice(loader, a.steps)):
        x, y = x.to(device), y.to(device)
        z = head(backbone(x))
        loss = supcon(z, y, a.temp)
        if cls_w:
            loss = loss + cls_w * F.cross_entropy(cls_head(z), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        window.append((loss.item(), retrieval_accuracy(z.detach(), y)))
        if (step + 1) % 50 == 0 or step == a.steps - 1:  # averages over the last 50 steps, single batches are noisy
            print(f"step {step + 1}/{a.steps} loss {np.mean([w[0] for w in window]):.4f} "
                  f"retrieval accuracy {np.mean([w[1] for w in window]):.2f}", flush=True)
            window = []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone.state_dict(), a.out)
    if val_groups:
        print(f"held-out {unit} AFTER training: retrieval accuracy "
              f"{evaluate(backbone, head, val_groups, Gv, per, 20, device):.2f} (chance {(per - 1) / (Gv * per - 1):.2f})")
    print(f"saved {a.out}; set model.noiseprint_ckpt to it "
          f"(forensic_width={a.width}, forensic_depth={a.depth})")


if __name__ == "__main__":
    main()
