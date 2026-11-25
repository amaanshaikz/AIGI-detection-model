"""Turn one dataset into a manifest CSV (path, type, mask, alts, method). Three subcommands.

folder   one folder of images that all share one type, plus an optional folder of masks matched by file name
         (CASIAv2, TGIF2, SAGI-D, Synthbuster ...). Mask names may add a suffix to the image's stem (_gt, _mask ...);
         common suffixes are tried automatically.
hf       a Hugging Face dataset with an image column, a label column and an optional mask column.
         Images are written to --export-dir with their ORIGINAL bytes (no re-encoding, so file format stays as the
         source made it). --streaming --limit N downloads only the rows kept.
inspect  print a Hugging Face dataset's real columns and label values from its first rows (needs network).
         Do this before converting a dataset whose schema you have not checked.

    python scripts/build_manifest.py inspect --dataset saberzl/SID_Set --split train
    python scripts/build_manifest.py hf --dataset saberzl/SID_Set --split train --streaming --limit 6000 \
        --label-map 0=real,1=full,2=edited --mask-col mask --source sidset \
        --export-dir data/raw/sidset --out data/manifests/sidset.csv
    python scripts/build_manifest.py folder --images data/raw/casia2/Tp --masks data/raw/casia2/GT \
        --type trad --source casia2 --out data/manifests/casia2.csv

Held-out generators: --filter-col generator --only-values flux.1-dev   (keep only these)
                     --filter-col generator --exclude-values flux.1-dev (drop these)
--dataset may also be a folder written by datasets.save_to_disk.
"""
import argparse
import csv
import io
import itertools
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TYPES = {"real", "full", "edited", "trad"}
FIELDS = ["path", "type", "mask", "alts", "method"]
MASK_SUFFIXES = ["", "_gt", "_GT", "_mask", "_Mask", "_MASK", "_m", "-mask", "_label"]


def write(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    counts = {t: sum(r["type"] == t for r in rows) for t in sorted(TYPES)}
    print(f"wrote {out}: {len(rows)} rows {counts}")


# ----------------------------------------------------------------------------- folder mode
def find_mask(masks: dict, stem: str, suffix: str):
    """Mask index maps a mask file's stem to its path. Try the image's stem with the given suffix,
    then with each common suffix."""
    for suf in ([suffix] if suffix else MASK_SUFFIXES):
        if stem + suf in masks:
            return masks[stem + suf]
    return None


def folder_mode(a):
    out_dir = Path(a.out).resolve().parent
    files = sorted(p for p in (Path(a.images).rglob("*") if a.recursive else Path(a.images).iterdir())
                   if p.suffix.lower() in IMG_EXT)
    masks = {}
    if a.masks:
        masks = {p.stem: p for p in Path(a.masks).rglob("*") if p.suffix.lower() in IMG_EXT}
    rows, missing = [], 0
    for p in files:
        mask = find_mask(masks, p.stem, a.mask_suffix)
        if a.type in ("edited", "trad") and mask is None:
            missing += 1  # a partial edit without its mask cannot train localization
            continue
        rows.append({"path": os.path.relpath(p.resolve(), out_dir), "type": a.type,
                     "mask": os.path.relpath(mask.resolve(), out_dir) if mask and a.type in ("edited", "trad") else "",
                     "alts": "", "method": a.source})
    if missing:
        print(f"skipped {missing} {a.type} images with no matching mask (check --masks / --mask-suffix)")
    if not rows:
        raise SystemExit(f"no usable images in {a.images}")
    random.Random(a.seed).shuffle(rows)
    write(rows[: a.limit] if a.limit else rows, a.out)


# ----------------------------------------------------------------------------- Hugging Face mode
def sniff_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def raw_bytes(value):
    """Original encoded bytes of an image cell (Image feature with decode=False, a path, or raw bytes)."""
    if isinstance(value, dict):
        if value.get("bytes"):
            return value["bytes"]
        if value.get("path") and Path(value["path"]).exists():
            return Path(value["path"]).read_bytes()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str) and Path(value).exists():
        return Path(value).read_bytes()
    raise ValueError(f"cannot read image cell of type {type(value).__name__}")


def open_hf(a, streaming):
    import datasets
    path = Path(a.dataset)
    if path.exists():
        # Local mirror: a save_to_disk folder, one parquet, or a directory of parquets.
        if path.is_file() and path.suffix == ".parquet":
            ds = datasets.load_dataset("parquet", data_files=str(path), split="train")
        elif path.is_dir() and any(path.rglob("*.parquet")) and not (path / "dataset_info.json").exists() \
                and not (path / "state.json").exists():
            files = sorted(str(p) for p in path.rglob("*.parquet"))
            ds = datasets.load_dataset("parquet", data_files=files, split="train")
        else:
            ds = datasets.load_from_disk(a.dataset)
            if isinstance(ds, datasets.DatasetDict):
                ds = ds[a.split]
        return ds.to_iterable_dataset() if streaming else ds
    return datasets.load_dataset(a.dataset, a.config, split=a.split, streaming=streaming)


def hf_examples(a):
    """Yields (index, example) lazily. --streaming pulls rows one by one (no full download) through a seeded
    shuffle buffer; otherwise the whole split is loaded and shuffled."""
    import datasets
    ds = open_hf(a, a.streaming)
    for col in (a.image_col, a.mask_col):  # keep original bytes: no decode, no re-encode
        if col and ds.features and col in ds.features and isinstance(ds.features[col], datasets.Image):
            ds = ds.cast_column(col, datasets.Image(decode=False))
    if a.filter_col and ds.features and a.filter_col not in ds.features:
        raise SystemExit(f"--filter-col {a.filter_col!r} is not a column of {a.dataset}; "
                         f"columns are {list(ds.features)}")
    if isinstance(ds, datasets.IterableDataset):
        # Shuffle buffers hold raw image bytes and hit pyarrow's 2GB offset limit (and
        # delay the first write until the buffer fills). Skip shuffle when buffer<=1.
        if a.buffer and a.buffer > 1:
            ds = ds.shuffle(seed=a.seed, buffer_size=a.buffer)
        yield from enumerate(ds)
        return
    idx = list(range(len(ds)))
    random.Random(a.seed).shuffle(idx)
    for i in idx:
        yield i, ds[i]


def csv_values(text):
    return {v for v in text.split(",") if v} if text else set()


def hf_mode(a):
    label_map = dict(kv.split("=", 1) for kv in a.label_map.split(","))
    assert set(label_map.values()) <= TYPES, f"label map values must be in {sorted(TYPES)}"
    only, exclude = csv_values(a.only_values), csv_values(a.exclude_values)
    exp, out_dir = Path(a.export_dir), Path(a.out).resolve().parent
    (exp / "images").mkdir(parents=True, exist_ok=True)
    (exp / "masks").mkdir(parents=True, exist_ok=True)
    rows, skipped, seen_labels, seen = [], Counter(), Counter(), 0
    for i, ex in hf_examples(a):
        if a.limit and len(rows) >= a.limit:
            break
        seen += 1
        if a.max_scan and seen > a.max_scan:
            print(f"stopped after scanning {a.max_scan} rows")
            break
        if a.filter_col:
            v = str(ex[a.filter_col])
            if (only and v not in only) or v in exclude:
                skipped["filtered out"] += 1
                continue
        label = str(ex[a.label_col])
        seen_labels[label] += 1
        typ = label_map.get(label)
        if typ is None:
            skipped["label not in --label-map"] += 1
            continue
        data = raw_bytes(ex[a.image_col])
        img_path = exp / "images" / f"{a.source}_{i:08d}{sniff_ext(data)}"
        mask_rel = ""
        if typ in ("edited", "trad"):
            cell = ex.get(a.mask_col) if a.mask_col else None
            if cell is None:
                skipped["tampered row without a mask"] += 1  # unusable for localization
                continue
            m = np.array(Image.open(io.BytesIO(raw_bytes(cell))).convert("L")) > 127
            mask_path = exp / "masks" / f"{a.source}_{i:08d}.png"
            Image.fromarray(m.astype(np.uint8) * 255).save(mask_path)
            mask_rel = os.path.relpath(mask_path.resolve(), out_dir)
        img_path.write_bytes(data)
        rows.append({"path": os.path.relpath(img_path.resolve(), out_dir), "type": typ, "mask": mask_rel,
                     "alts": "", "method": a.source})
        if len(rows) % 1000 == 0:
            print(f"  {len(rows)} rows kept ({seen} scanned)")
    if skipped:
        print(f"skipped rows: {dict(skipped)}")
    if not rows:
        raise SystemExit(
            f"no rows kept from {a.dataset} [{a.split}]. Label values seen in column {a.label_col!r}: "
            f"{dict(seen_labels) or 'none (filters removed everything, or the split is empty)'}. "
            f"--label-map was {a.label_map!r}. Run `build_manifest.py inspect` to see the real schema.")
    write(rows, a.out)


def inspect_mode(a):
    ds = open_hf(a, streaming=True)
    first = list(itertools.islice(ds, a.n))
    if not first:
        raise SystemExit("the split is empty")
    print(f"{a.dataset} [{a.split}]: first {len(first)} rows")
    for col in first[0]:
        vals = [r[col] for r in first]
        v0 = vals[0]
        if isinstance(v0, (bytes, bytearray)) or (isinstance(v0, dict) and ("bytes" in v0 or "path" in v0)) \
                or hasattr(v0, "size"):
            kind = "image/bytes" + (f" e.g. {v0.size}" if hasattr(v0, "size") else "")
            print(f"  {col:18s} {kind}   (None in {sum(v is None for v in vals)} rows)")
        else:
            counts = Counter(str(v) for v in vals).most_common(8)
            print(f"  {col:18s} {type(v0).__name__:8s} {counts}")
    print("Set --image-col / --label-col / --mask-col / --label-map from the above.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("folder")
    f.add_argument("--images", required=True)
    f.add_argument("--masks")
    f.add_argument("--mask-suffix", default="", help="text after the image stem in mask names; default: try common ones")
    f.add_argument("--type", required=True, choices=sorted(TYPES))
    f.add_argument("--recursive", action="store_true")
    h = sub.add_parser("hf")
    i = sub.add_parser("inspect")
    for p in (h, i):
        p.add_argument("--dataset", required=True, help="Hugging Face repo id, or a save_to_disk folder")
        p.add_argument("--config")
        p.add_argument("--split", default="train")
    i.add_argument("--n", type=int, default=50, help="rows to look at")
    h.add_argument("--image-col", default="image")
    h.add_argument("--label-col", default="label")
    h.add_argument("--mask-col")
    h.add_argument("--label-map", required=True, help="e.g. 0=real,1=full,2=edited  (unlisted labels are skipped)")
    h.add_argument("--export-dir", required=True)
    h.add_argument("--streaming", action="store_true", help="download only the rows kept (use with --limit)")
    # Keep this small: large image bytes in a big shuffle buffer hit pyarrow's 2GB offset limit
    # ("offset overflow while concatenating arrays").
    h.add_argument("--buffer", type=int, default=128, help="shuffle buffer for --streaming (keep small for images)")
    h.add_argument("--filter-col", help="keep or drop rows by this column's value (e.g. generator)")
    h.add_argument("--only-values", help="comma-separated values to keep")
    h.add_argument("--exclude-values", help="comma-separated values to drop")
    h.add_argument("--max-scan", type=int, default=0, help="give up after scanning this many rows (0 = no limit)")
    for p in (f, h):
        p.add_argument("--source", required=True, help="short name, stored in the method column for per-source reports")
        p.add_argument("--out", required=True)
        p.add_argument("--limit", type=int, help="keep at most this many rows")
        p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"folder": folder_mode, "hf": hf_mode, "inspect": inspect_mode}[a.mode](a)


if __name__ == "__main__":
    main()
