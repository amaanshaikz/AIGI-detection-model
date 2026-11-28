"""Check that every path in the manifests exists (run after unpacking the data bundle on a new machine).

    python scripts/check_data.py data/train.csv data/val.csv data/manifests/*.csv
"""
import csv
import sys
from pathlib import Path

bad = 0
for m in map(Path, sys.argv[1:]):
    rows = list(csv.DictReader(open(m, newline="")))
    types = {}
    miss = 0
    for r in rows:
        types[r["type"]] = types.get(r["type"], 0) + 1
        for col in ("path", "mask"):
            if r.get(col) and not (m.parent / r[col]).exists():
                miss += 1
        for a in (r.get("alts") or "").split(";"):
            if a and not (m.parent / a).exists():
                miss += 1
    print(f"{'OK  ' if not miss else 'FAIL'} {m}: {len(rows)} rows {types}" + (f", {miss} missing files" if miss else ""))
    bad += bool(miss)
sys.exit(1 if bad else 0)
