"""Merge per-source manifests into one training (or test) manifest, with a cap per source.

Capping is how you balance the mix: a 2.7M-image source should not drown a 50K-image one.
Paths are rewritten relative to the output manifest's folder.

    python scripts/merge_manifests.py --out data/train.csv \
        data/manifests/communityforensics.csv:60000 data/manifests/sidset_train.csv:40000 \
        data/manifests/casia2.csv:all
"""
import argparse
import csv
import os
import random
from pathlib import Path

FIELDS = ["path", "type", "mask", "alts", "method"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="manifest.csv[:cap]  (cap = number of rows, or 'all')")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_dir = Path(a.out).resolve().parent
    rng = random.Random(a.seed)
    merged, seen = [], set()
    for spec in a.inputs:
        path, _, cap = spec.partition(":")
        src_dir = Path(path).resolve().parent
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        rng.shuffle(rows)
        if cap and cap != "all":
            rows = rows[: int(cap)]
        kept = 0
        for r in rows:
            for k in ("path", "mask"):
                if r.get(k):
                    r[k] = os.path.relpath((src_dir / r[k]).resolve(), out_dir)
            if r.get("alts"):
                r["alts"] = ";".join(os.path.relpath((src_dir / x).resolve(), out_dir) for x in r["alts"].split(";") if x)
            if r["path"] in seen:  # the same file listed twice would silently up-weight it
                continue
            seen.add(r["path"])
            r.setdefault("method", Path(path).stem)
            r["method"] = r.get("method") or Path(path).stem
            merged.append({k: r.get(k, "") for k in FIELDS})
            kept += 1
        print(f"  {Path(path).name:40s} {kept:8d} rows")
    rng.shuffle(merged)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)
    counts = {t: sum(r["type"] == t for r in merged) for t in ("real", "full", "edited", "trad")}
    print(f"wrote {a.out}: {len(merged)} rows {counts}")


if __name__ == "__main__":
    main()
