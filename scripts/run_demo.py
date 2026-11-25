"""One command for the whole showcase: build the demo data, pretrain the trace CNNs, train, calibrate,
and write two reports (seen generator styles, and a held-out generator style).

    python scripts/run_demo.py                       # full demo
    python scripts/run_demo.py --fast                # quick plumbing check (a few minutes, weak results)
    python scripts/run_demo.py --source-dir ~/photos # use your own photos as the base images (better)

Then open report/test/report.html and report/unseen/report.html in a browser.
Everything is generated locally; nothing is downloaded.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTE = ("DEMO: the test images are real photos edited with classical image processing that imitates generator "
        "traces (no AI model made them), and the model has a small random backbone. This shows the pipeline "
        "working end to end and learning on held-out photos. It does not measure accuracy on real "
        "AI-generated or AI-edited images.")


def run(label, *args):
    print(f"\n=== {label} ===\n$ " + " ".join(str(a) for a in args), flush=True)
    start = time.time()
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)
    print(f"--- done in {time.time() - start:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", help="folder of ordinary photos; omit to use the built-in samples")
    ap.add_argument("--config", default=str(ROOT / "configs/demo.yaml"))
    ap.add_argument("--epochs", type=int, help="training epochs (default: from the config)")
    ap.add_argument("--pretrain-epochs", type=int, default=2, help="epochs for the two trace-CNN pretraining stages")
    ap.add_argument("--fast", action="store_true", help="small data and few epochs, for a quick plumbing check")
    args = ap.parse_args()
    data, runs = "data/demo", "runs/demo"
    n = dict(train=360, val=80, test=140, unseen=100)
    if args.fast:
        n, args.epochs, args.pretrain_epochs = dict(train=120, val=40, test=60, unseen=40), args.epochs or 4, 1

    run("1/6 build the demo dataset", "scripts/make_demo_data.py", "--out", data, "--n-train", n["train"],
        "--n-val", n["val"], "--n-test", n["test"], "--n-unseen", n["unseen"],
        *(["--source-dir", args.source_dir] if args.source_dir else []))
    (ROOT / runs).mkdir(parents=True, exist_ok=True)
    run("2/6 pretrain the edge prior (stage 1b)", "scripts/pretrain_edge.py", "--config", args.config,
        "--manifest", f"{data}/train.csv", "--out", f"{runs}/edge_prior.pt", "--epochs", args.pretrain_epochs,
        "--batch-size", 8)
    run("3/6 pretrain the generator fingerprint (stage 1a)", "scripts/pretrain_fingerprint.py",
        "--pairs", f"{data}/fp_pairs.csv", "--out", f"{runs}/fingerprint.pt", "--width", 24, "--depth", 6,
        "--out-ch", 16, "--epochs", args.pretrain_epochs, "--batch-size", 32, "--queue", 1024, "--topk", 32,
        "--workers", 0)

    override = {"base": str(Path(args.config).resolve())}
    if args.epochs:
        e = args.epochs
        override["train"] = {"epochs": e, "curriculum": [[0, 1], [max(1, e * 2 // 5), 2], [max(2, e * 7 // 10), 3]]}
    cfg_path = ROOT / runs / "run_config.yaml"
    cfg_path.write_text(yaml.safe_dump(override))
    run("4/6 train (stages 2-3)", "scripts/train.py", "--config", cfg_path)
    run("5/6 calibrate thresholds on the validation photos", "scripts/calibrate.py", "--ckpt", f"{runs}/best.pt",
        "--manifest", f"{data}/val.csv")
    run("6/6 report: test split (new photos, same generator styles)", "scripts/report.py", "--ckpt", f"{runs}/best.pt",
        "--manifest", f"{data}/test.csv", "--out", "report/test", "--note", NOTE,
        "--title", "Test report: held-out photos, generator styles seen in training")
    run("6/6 report: held-out generator (new photos AND a generator style never seen in training)", "scripts/report.py",
        "--ckpt", f"{runs}/best.pt", "--manifest", f"{data}/test_unseen.csv", "--out", "report/unseen", "--note",
        NOTE, "--title", "Test report: held-out photos and an unseen generator style")
    print("\nDone. Open report/test/report.html and report/unseen/report.html in a browser.")


if __name__ == "__main__":
    main()
