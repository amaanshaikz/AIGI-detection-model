"""One command from nothing to a trained model and test reports.

    python scripts/run_all.py --preset laptop

Steps (each is also a script you can run on its own):
  1. prepare_data.py        download + convert + merge + audit      -> data/train.csv, data/val.csv, data/manifests/*.csv
  2. pretrain_edge.py       train the edge prior                    -> runs/<preset>/edge_prior.pt
  3. build_fp_pairs.py +    train the generator-fingerprint CNN     -> runs/<preset>/fingerprint.pt
     pretrain_fingerprint.py   (needs diffusers and a VAE from the Hub)
  4. pretrain_noiseprint.py train the camera noise-print CNN, or    -> runs/<preset>/noiseprint.pt
     convert_noiseprint.py  convert published Noiseprint weights (--noiseprint-weights)
  5. train.py               train the model                         -> runs/<preset>/best.pt
  6. calibrate.py           pick thresholds on the validation set   -> runs/<preset>/thresholds.json
  7. report.py              one HTML report per test manifest       -> report/<test id>/report.html

Steps 2-4 are optional: if one fails it prints a warning and the model uses a random frozen network in its place
(much weaker). Skip any with --skip-edge / --skip-fingerprint / --skip-noiseprint. See the README for camera data.

Needs: `huggingface-cli login` and DINOv3 access for real runs (the laptop preset uses the gated ViT-S/16).
Flags it does not know are passed to prepare_data.py (for example --only, --skip, --force, --with-vae).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
S = ROOT / "scripts"


def run(label, *cmd, optional=False):
    """Run a step. An optional step that fails prints a warning and returns False instead of stopping the run."""
    print(f"\n=== {label} ===\n$ " + " ".join(str(c) for c in cmd), flush=True)
    start = time.time()
    ok = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT).returncode == 0
    if not ok and not optional:
        raise SystemExit(f"step failed: {label}")
    print(f"--- {'done' if ok else 'FAILED (continuing without it)'} in {time.time() - start:.0f} s", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="laptop", choices=["laptop", "cluster"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--skip-data", action="store_true", help="use the data already in --data")
    ap.add_argument("--base-config", help="override the model/training config the run builds on")
    ap.add_argument("--epochs", type=int, help="training epochs (default: from the config)")
    ap.add_argument("--edge-epochs", type=int, default=5)
    ap.add_argument("--edge-batch", type=int, default=16)
    ap.add_argument("--skip", nargs="+", metavar="ID", help="source ids prepare_data.py should skip (e.g. the manual ones)")
    ap.add_argument("--skip-edge", action="store_true")
    # generator fingerprint
    ap.add_argument("--skip-fingerprint", action="store_true")
    ap.add_argument("--vae", nargs="+", default=["sd15", "sdxl"], help="VAEs for the fingerprint pairs (`pseudo` = tests only)")
    ap.add_argument("--fp-pairs", type=int, default=6000, help="number of fingerprint pairs to build")
    ap.add_argument("--fp-crop", type=int, default=256)
    ap.add_argument("--fp-epochs", type=int, default=10)
    ap.add_argument("--fp-batch", type=int, default=256)
    ap.add_argument("--fp-queue", type=int, default=16384)
    ap.add_argument("--fp-topk", type=int, default=256)
    # camera noise print
    ap.add_argument("--skip-noiseprint", action="store_true")
    ap.add_argument("--noiseprint-weights", help="a Noiseprint model_qf*.pth to CONVERT instead of training (non-profit license)")
    ap.add_argument("--camera-dirs", help="folder with one sub-folder per camera model: trains the noise print on it")
    ap.add_argument("--np-steps", type=int, default=3000)
    ap.add_argument("--np-groups", type=int, default=8)
    ap.add_argument("--np-per-group", type=int, default=4)
    ap.add_argument("--report-levels", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--type-weights", help="training mix: 'natural' (as in the data) or shares like "
                    "'real=0.4,full=0.25,edited=0.35' (default: the config's data.type_weights)")
    ap.add_argument("--forensic-dir", help="where the edge / fingerprint / noise-print CNNs are saved and reused "
                    "(default runs/<name>); point several runs at one folder to train the CNNs once")
    ap.add_argument("--train-only", action="store_true", help="stop after training (no calibration or reports)")
    ap.add_argument("--run-name", help="name of this run: outputs go to runs/<name> and report/<name> (default: preset)")
    ap.add_argument("--redo", action="store_true", help="redo every stage. By default a stage whose output already "
                    "exists in runs/<name> is reused and training resumes from last.pt, so a re-submitted job "
                    "continues where the last one stopped")
    args, extra = ap.parse_known_args()
    name = args.run_name or args.preset
    runs = f"runs/{name}"
    cfg_path = ROOT / "configs" / f"real_{name}.yaml"
    fdir = args.forensic_dir or runs

    def have(path):
        """True if a stage's output exists and may be reused."""
        hit = not args.redo and (ROOT / path).exists()
        if hit:
            print(f"\n=== reusing {path} (delete it or pass --redo to rebuild) ===", flush=True)
        return hit

    if not args.skip_data:
        run("1/7 download, convert, merge and audit the data", S / "prepare_data.py", "run", "--preset", args.preset,
            "--out", args.data, "--config-out", cfg_path,
            *(["--base-config", args.base_config] if args.base_config else []),
            *(["--skip", *args.skip] if args.skip else []), *extra)
    summary = yaml.safe_load((ROOT / args.data / "summary.json").read_text())
    tests = summary["test_manifests"]
    (ROOT / runs).mkdir(parents=True, exist_ok=True)
    (ROOT / fdir).mkdir(parents=True, exist_ok=True)

    from aigi.config import load_config
    mcfg = load_config(str(cfg_path))["model"]
    width, depth, fp_ch = mcfg.get("forensic_width", 64), mcfg.get("forensic_depth", 17), mcfg["fingerprint_ch"]
    ckpts = {}

    if not args.skip_edge:
        if have(f"{fdir}/edge_prior.pt") or run("2/7 pretrain the edge prior", S / "pretrain_edge.py", "--config", cfg_path, "--manifest",
               f"{args.data}/train.csv", "--out", f"{fdir}/edge_prior.pt", "--epochs", args.edge_epochs,
               "--batch-size", args.edge_batch, optional=True):
            ckpts["edge_prior_ckpt"] = f"{fdir}/edge_prior.pt"

    if not args.skip_fingerprint:
        pairs = f"{args.data}/fp_pairs_{Path(fdir).name}"
        if (have(f"{fdir}/fingerprint.pt") or (have(f"{pairs}/pairs.csv") or run("3/7 build fingerprint pairs (needs diffusers and a VAE from the Hub)", S / "build_fp_pairs.py",
               "--manifest", f"{args.data}/train.csv", "--out", pairs, "--n", args.fp_pairs, "--crop", args.fp_crop,
               "--vae", *args.vae, optional=True)) and \
           run("3/7 train the generator fingerprint CNN", S / "pretrain_fingerprint.py", "--pairs", f"{pairs}/pairs.csv",
               "--out", f"{fdir}/fingerprint.pt", "--width", width, "--depth", depth, "--out-ch", fp_ch,
               "--epochs", args.fp_epochs, "--batch-size", args.fp_batch, "--queue", args.fp_queue,
               "--topk", args.fp_topk, optional=True)):
            ckpts["fingerprint_ckpt"] = f"{fdir}/fingerprint.pt"

    if not args.skip_noiseprint and have(f"{fdir}/noiseprint.pt"):
        ckpts["noiseprint_ckpt"] = f"{fdir}/noiseprint.pt"
    elif not args.skip_noiseprint:
        if args.noiseprint_weights:
            ok = run("4/7 convert published Noiseprint weights (non-profit license)", S / "convert_noiseprint.py",
                     "--src", args.noiseprint_weights, "--out", f"{fdir}/noiseprint.pt", optional=True)
        else:
            cams = ["--labels", "folders", "--camera-dirs", args.camera_dirs] if args.camera_dirs else ["--labels", "auto"]
            ok = run("4/7 train the camera noise-print CNN", S / "pretrain_noiseprint.py", "--manifest",
                     f"{args.data}/train.csv", "--out", f"{fdir}/noiseprint.pt", "--steps", args.np_steps,
                     "--width", width, "--depth", depth, "--groups", args.np_groups, "--per-group", args.np_per_group,
                     *cams, optional=True)
        if ok:
            ckpts["noiseprint_ckpt"] = f"{fdir}/noiseprint.pt"
    wanted = ["edge_prior_ckpt", "fingerprint_ckpt"] + (["noiseprint_ckpt"] if mcfg.get("use_noiseprint", True) else [])
    missing = [k.replace("_ckpt", "") for k in wanted if k not in ckpts]
    if missing:
        print(f"\nWARNING: training continues with RANDOM frozen weights for: {', '.join(missing)}")

    run_cfg = {"base": str(cfg_path), "model": ckpts, "train": {"out_dir": runs}}
    if args.epochs:
        run_cfg["train"]["epochs"] = args.epochs
    if args.type_weights:
        tw = None if args.type_weights == "natural" else \
            {k: float(v) for k, v in (kv.split("=") for kv in args.type_weights.split(","))}
        run_cfg["data"] = {"type_weights": tw}
    run_cfg_path = ROOT / runs / "run_config.yaml"
    run_cfg_path.write_text(yaml.safe_dump(run_cfg))
    resume = ["--resume", f"{runs}/last.pt"] if have(f"{runs}/last.pt") else []
    run("5/7 train" + (" (resuming from last.pt)" if resume else ""), S / "train.py", "--config", run_cfg_path, *resume)
    if args.train_only:
        print(f"\nTraining done (--train-only). Model: {runs}/best.pt  curve: {runs}/history.csv")
        return
    run("6/7 calibrate thresholds on the validation set", S / "calibrate.py", "--ckpt", f"{runs}/best.pt",
        "--manifest", f"{args.data}/val.csv")
    if not tests:
        print("\nno test manifests were produced; nothing to report on. Add test sources (see `prepare_data.py list`).")
    for tid in tests:
        run(f"7/7 report on {tid}", S / "report.py", "--ckpt", f"{runs}/best.pt", "--manifest",
            f"{args.data}/manifests/{tid}.csv", "--out", f"report/{name}/{tid}", "--levels", *args.report_levels,
            "--title", f"Test report: {tid}")
    print(f"\nAll done. Model: {runs}/best.pt   Reports: " + (", ".join(f"report/{name}/{t}/report.html" for t in tests) or "none"))


if __name__ == "__main__":
    main()
