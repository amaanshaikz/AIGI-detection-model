"""Evaluate a trained model on a manifest and write a showcase report: figures, tables, HTML, JSON.

    python scripts/report.py --ckpt runs/demo/best.pt --manifest data/demo/test.csv --out report/

Needs thresholds.json next to the checkpoint (python scripts/calibrate.py ...), or pass --thresholds.
Open report/report.html in a browser.

Metrics, all on images the model never saw:
    detection     ROC-AUC of the score, balanced accuracy at the calibrated threshold, false-alarm rate on real images
    localization  F1 and IoU of the thresholded mask on partial edits (edited, trad), and the fake-pixel
                  fraction wrongly marked on real images
    robustness    the same numbers after degradations of increasing severity
"""
import argparse
import csv
import html
import shutil
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.data import load_mask, load_rgb, read_manifest  # noqa: E402
from aigi.degrade import degrade  # noqa: E402
from aigi.infer import decide, load_model, predict  # noqa: E402
KINDS = ("real", "full", "edited", "trad")  # ground-truth kinds in a manifest, used to group the gallery

LEVEL_NAMES = {1: "clean", 2: "mild", 3: "moderate", 4: "heavy"}


def evaluate(model, cfg, rows, methods, th, level, device, keep_images=True):
    """Per-image results. Metrics are computed here, so full-size images and masks are kept only for the gallery
    candidates (the first image of each type+method), not for every image: a test set of large photos would
    otherwise need tens of GB of RAM."""
    out, kept = [], set()
    for i, row in enumerate(rows):
        img = load_rgb(row["path"])
        gt = load_mask(row, img.shape[:2])
        if level > 1:
            img = degrade(img, level, np.random.default_rng(i))
        pred = predict(model, img, cfg, device)
        dec = decide(pred, th)
        r = {"row": row, "method": methods[i], "dec": {"fake": dec["fake"], "score": dec["score"]},
             "pred": {k: v for k, v in pred.items() if k != "mask"}}
        if row["type"] in ("edited", "trad"):
            r["f1"], r["iou"] = f1_iou(pred["mask"], gt, th["mask"])
        if row["type"] == "real":
            r["fp_frac"] = float((pred["mask"] >= th["mask"]).mean())
        key = (row["type"], methods[i])
        if keep_images and key not in kept:
            kept.add(key)
            r.update(img=img, gt=gt, dec=dec, pred=pred)
        out.append(r)
    return out


def f1_iou(prob, gt, thr):
    pred = prob >= thr
    gt = gt.astype(bool)
    tp = (pred & gt).sum()
    return 2 * tp / (pred.sum() + gt.sum() + 1e-9), tp / ((pred | gt).sum() + 1e-9)


def by_format(res, labels, scores):
    """Shortcut check: detection AUC inside each file format. If the overall AUC is high but the AUC among only
    JPEGs (or only PNGs) is much lower, the model is reading the file format, not the image."""
    fmts = np.array([Path(r["row"]["path"]).suffix.lower().replace(".jpeg", ".jpg") for r in res])
    out = {}
    for f in sorted(set(fmts)):
        sel = fmts == f
        y = labels[sel]
        out[f] = {"n": int(sel.sum()), "n_fake": int(y.sum()),
                  "auc": float(roc_auc_score(y, scores[sel])) if 0 < y.sum() < len(y) else None}
    return out


def summarize(res, th):
    labels = np.array([r["row"]["type"] != "real" for r in res]).astype(int)
    scores = np.array([r["pred"]["score"] for r in res])
    flagged = np.array([r["dec"]["fake"] for r in res])
    real = labels == 0
    partial = [r for r in res if "f1" in r]
    f1s, ious = [r["f1"] for r in partial], [r["iou"] for r in partial]
    by_method = {}
    for r in res:
        d = by_method.setdefault(f'{r["method"]} / {r["row"]["type"]}', {"type": r["row"]["type"], "n": 0, "flagged": 0, "f1": []})
        d["n"] += 1
        d["flagged"] += int(r["dec"]["fake"])
        if r["row"]["type"] in ("edited", "trad"):
            d["f1"].append(r["f1"])
    return {
        "n": len(res),
        "auc": float(roc_auc_score(labels, scores)) if 0 < labels.sum() < len(labels) else None,
        "balanced_acc": float(((flagged[~real]).mean() + (~flagged[real]).mean()) / 2),
        "detection_rate": float(flagged[~real].mean()),
        "false_alarm_rate": float(flagged[real].mean()),
        "mask_f1": float(np.mean(f1s)) if f1s else None,
        "mask_iou": float(np.mean(ious)) if ious else None,
        "false_pixel_fraction_on_real": float(np.mean([r["fp_frac"] for r in res if "fp_frac" in r]))
        if any("fp_frac" in r for r in res) else None,
        "by_format": by_format(res, labels, scores),
        "by_method": {m: {"type": d["type"], "n": d["n"], "flagged": d["flagged"] / d["n"],
                          "mask_f1": float(np.mean(d["f1"])) if d["f1"] else None} for m, d in by_method.items()},
    }


def gallery(res, th, path, per_type=2):
    picks = []
    for t in KINDS:  # first examples of each kind, taking different methods where possible
        seen, chosen = set(), []
        for r in res:
            if "img" in r and r["row"]["type"] == t and r["method"] not in seen and len(chosen) < per_type:
                seen.add(r["method"])
                chosen.append(r)
        picks += chosen
    fig, axes = plt.subplots(len(picks), 4, figsize=(9.5, 2.35 * len(picks)))
    for ax_row, r in zip(axes, picks):
        img, gt, p, dec = r["img"], r["gt"], r["pred"], r["dec"]
        overlay = img.copy().astype(float)
        overlay[dec["mask"] > 0] = 0.55 * overlay[dec["mask"] > 0] + 0.45 * np.array([255, 0, 0])
        ok = dec["fake"] == (r["row"]["type"] != "real")
        for ax, im, cmap, title in zip(ax_row, [img, gt, p["mask"], overlay.astype(np.uint8)],
                                       [None, "gray", "inferno", None],
                                       ["input", "ground truth", "predicted heatmap", "final mask"]):
            ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if ax is ax_row[0]:
                ax.set_ylabel(f"true: {r['row']['type']}\n({r['method']})", fontsize=7)
            if ax_row is axes[0]:
                ax.set_title(title, fontsize=9)
        verdict = f"{'FAKE' if dec['fake'] else 'REAL'} {p['score']:.2f}"
        ax_row[3].set_xlabel(verdict, fontsize=8, color="green" if ok else "red")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def robustness_fig(per_level, path):
    levels = sorted(per_level)
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for k, (key, label) in enumerate([("auc", "detection AUC"), ("mask_f1", "mask F1 (partial edits)")]):
        vals = [per_level[l][key] or 0 for l in levels]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.36, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, [LEVEL_NAMES[l] for l in levels])
    ax.set_ylim(0, 1.1)
    ax.set_title("Robustness to degradations (JPEG, blur, noise, resize...)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def table(headers, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--thresholds")
    ap.add_argument("--out", default="report")
    ap.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4], help="extra degradation levels to test")
    ap.add_argument("--title", default="Image forgery detection and localization: test report")
    ap.add_argument("--note", default="", help="a caveat shown at the top of the report")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device)
    th = json.loads(Path(args.thresholds or Path(args.ckpt).parent / "thresholds.json").read_text())
    rows = read_manifest(args.manifest)
    with open(args.manifest, newline="") as f:
        methods = [r.get("method") or r["type"] for r in csv.DictReader(f)]

    per_level, clean = {}, None
    for level in [1] + list(args.levels):
        print(f"evaluating {LEVEL_NAMES[level]} ({len(rows)} images)...")
        res = evaluate(model, cfg, rows, methods, th, level, device, keep_images=level == 1)
        per_level[level] = summarize(res, th)
        if level == 1:
            clean = res
    s = per_level[1]
    gallery(clean, th, out / "gallery.png")
    robustness_fig(per_level, out / "robustness.png")
    preview = Path(args.manifest).parent / "preview.png"  # the demo dataset's sample sheet, if present
    if preview.exists():
        shutil.copy(preview, out / "dataset_preview.png")
    (out / "results.json").write_text(json.dumps({"thresholds": th, "per_level": per_level}, indent=2))

    method_rows = [[m, d["type"], d["n"], pct(d["flagged"]), pct(d["mask_f1"])] for m, d in sorted(s["by_method"].items())]
    level_rows = [[LEVEL_NAMES[l], f"{per_level[l]['auc']:.3f}", pct(per_level[l]["balanced_acc"]),
                   pct(per_level[l]["false_alarm_rate"]), pct(per_level[l]["mask_f1"])] for l in sorted(per_level)]
    note = f'<p class="note">{html.escape(args.note)}</p>' if args.note else ""
    fmt_rows = [[f, d["n"], d["n_fake"], f"{d['auc']:.3f}" if d["auc"] is not None else "n/a (one class)"]
                for f, d in s["by_format"].items()]
    page = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(args.title)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;margin:.6em 0}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:left}}
th{{background:#f3f3f3}}img{{max-width:100%}}.note{{background:#fff4d6;border:1px solid #e6c35c;padding:.7em 1em}}
.kpi{{display:flex;gap:1.2em;flex-wrap:wrap}}.kpi div{{background:#f3f7ff;border-radius:8px;padding:.6em 1em}}
.kpi b{{display:block;font-size:1.5em}}</style>
<h1>{html.escape(args.title)}</h1>{note}
<p>{s['n']} test images the model never saw. Thresholds were chosen on a separate validation set:
detection {th['det']:.2f}, mask {th['mask']:.2f}.</p>
<div class="kpi">
<div><b>{s['auc']:.3f}</b>detection AUC</div><div><b>{pct(s['balanced_acc'])}</b>balanced accuracy</div>
<div><b>{pct(s['false_alarm_rate'])}</b>false alarms on real</div><div><b>{pct(s['mask_f1'])}</b>mask F1 (partial edits)</div></div>
{'<h2>Test set</h2><p>One example of each way the test images were made (red outline = the edited region).</p><img src="dataset_preview.png">' if preview.exists() else ''}
<h2>1. Example outputs</h2>
<p>Each row: the input, the true mask, the model's heatmap, and the final mask in red. The text under the last
picture is the verdict (green = real/fake call correct).</p><img src="gallery.png">
<h2>2. Results by kind of edit</h2>
<p>"Flagged fake" is the share of images called fake: for real images it is the false-alarm rate, for the rest
the detection rate. Mask F1 is the overlap between the predicted and true regions (1.0 is perfect).</p>
{table(["edit method", "true type", "images", "flagged fake", "mask F1"], method_rows)}
<h2>3. Robustness</h2><p>The same test images after progressively heavier degradations.</p>
{table(["degradation", "AUC", "balanced accuracy", "false alarms", "mask F1"], level_rows)}
<img src="robustness.png" width="520">
<h2>4. Shortcut check: AUC inside each file format</h2>
<p>If the overall AUC is much higher than the AUC among images of one format, the model partly reads the file format
(JPEG vs PNG) instead of the image. Close numbers mean it does not.</p>
{table(["format", "images", "of which fake", "AUC within format"], fmt_rows)}
<h2>5. How to reproduce</h2><pre>python scripts/calibrate.py --ckpt {html.escape(args.ckpt)} --manifest VALIDATION.csv
python scripts/report.py --ckpt {html.escape(args.ckpt)} --manifest {html.escape(args.manifest)} --out {html.escape(args.out)}</pre>"""
    (out / "report.html").write_text(page)
    print(f"wrote {out / 'report.html'}")
    print(json.dumps({k: s[k] for k in ("auc", "balanced_acc", "false_alarm_rate", "mask_f1", "by_format")}, indent=2))


if __name__ == "__main__":
    main()
