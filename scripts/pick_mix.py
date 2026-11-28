"""Pick the training mix (type shares) from a sweep of short runs, by the same held-out score train.py uses to
choose its best epoch: the mean of validation AUC and partial-edit mask F1, best epoch of each run.

    python scripts/pick_mix.py --profile a100_40gb
        reads  runs/sweep_<tag>_<profile>/history.csv  for every tag in MIXES
        writes runs/best_mix_<profile>.txt  (the winning --type-weights value) and runs/sweep_<profile>.csv
"""
import argparse
import csv
import math
from pathlib import Path

MIXES = {  # tag: --type-weights value
    "natural": "natural",                                 # as the data is (29% real, 52% full, 18% edited)
    "balanced": "real=0.3334,full=0.3333,edited=0.3333",  # one third each
    "mix40": "real=0.4,full=0.25,edited=0.35",            # proposed default: more real, more edited
    "real50": "real=0.5,full=0.2,edited=0.3",             # real:fake 1:1
}
DEFAULT = "mix40"


def best_score(history: Path):
    best = None
    with open(history, newline="") as f:
        for r in csv.DictReader(f):
            vals = [float(r[k]) for k in ("val_auc", "val_f1") if r[k] not in ("", "nan")]
            vals = [v for v in vals if not math.isnan(v)]
            if vals:
                s = sum(vals) / len(vals)
                if best is None or s > best[0]:
                    best = (s, float(r["val_auc"]), float(r["val_f1"]), int(r["epoch"]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    rows = []
    for tag, tw in MIXES.items():
        h = Path(a.runs) / f"sweep_{tag}_{a.profile}" / "history.csv"
        b = best_score(h) if h.exists() else None
        rows.append((tag, tw, b))
        print(f"{tag:9s} {tw:40s} " + (f"score {b[0]:.4f}  (AUC {b[1]:.4f}, mask F1 {b[2]:.4f}, epoch {b[3]})" if b
                                        else "no result"))
    done = [r for r in rows if r[2]]
    if not done:
        raise SystemExit("no sweep results found; the full run will use the default mix")
    win = max(done, key=lambda r: (r[2][0], r[0] == DEFAULT))  # ties go to the default
    with open(Path(a.runs) / f"sweep_{a.profile}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mix", "type_weights", "score", "val_auc", "val_f1", "best_epoch"])
        for tag, tw, b in rows:
            w.writerow([tag, tw, *(b or ["", "", "", ""])])
    (Path(a.runs) / f"best_mix_{a.profile}.txt").write_text(win[1] + "\n")
    print(f"\nbest mix: {win[0]} ({win[1]}) -> {a.runs}/best_mix_{a.profile}.txt")


if __name__ == "__main__":
    main()
