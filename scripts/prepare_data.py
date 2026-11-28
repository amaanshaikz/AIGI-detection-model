"""One command to download, convert, merge and audit all the training / validation / test data.

    python scripts/prepare_data.py list    --preset laptop        # what it will fetch, and what is already there
    python scripts/prepare_data.py inspect sidset_train           # show a dataset's REAL columns (needs network)
    python scripts/prepare_data.py run     --preset laptop        # download + convert + merge + audit
    python scripts/prepare_data.py run     --preset laptop --dry-run

What it does, per source in the preset:
  Hugging Face sources  streamed straight from the Hub: only the rows kept are downloaded (see the caps below).
  Manual sources        datasets with no Hugging Face copy (CASIAv2, SAGI-D, TGIF2 ...). Download them yourself,
                        put them under data/raw/<id>/ in the layout `list` prints, and `run` picks them up.
Then it merges the per-source manifests into data/train.csv and data/val.csv, keeps every test source as its own
manifest (data/manifests/<id>.csv), audits train.csv for format/size shortcuts, and writes
configs/real_<preset>.yaml and data/summary.json.

Sources that fail (network, login, a changed schema) are reported at the end and skipped, never silently.
Schemas marked UNVERIFIED were not checked against the real dataset: run `inspect <id>` first.
Gated datasets need `huggingface-cli login`. Check each license before you use or redistribute the data.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TYPES = ("real", "full", "edited", "trad")

# ----------------------------------------------------------------------------- Hugging Face sources
# label_map: label value in the dataset -> our type. real = authentic, full = fully generated,
#            edited = AI-edited with a mask, trad = classic manipulation with a mask.
HF = [
    dict(id="sidset_train", role="train", dataset="saberzl/SID_Set", split="train", image_col="image",
         label_col="label", mask_col="mask", label_map="0=real,1=full,2=edited", license="CC BY 4.0",
         schema="verified from the dataset card"),
    dict(id="sidset_val", role="val", dataset="saberzl/SID_Set", split="validation", image_col="image",
         label_col="label", mask_col="mask", label_map="0=real,1=full,2=edited", license="CC BY 4.0",
         schema="verified from the dataset card"),
    # flux.1-dev is held out of training and used for validation: a real held-out generator.
    dict(id="sofake_train", role="train", dataset="saberzl/So-Fake-Set", split="train", image_col="image",
         label_col="label", mask_col="mask", label_map="real=real,full_synthetic=full,tampered=edited",
         filter_col="generator", exclude_values="flux.1-dev", license="see the dataset card",
         schema="UNVERIFIED: inferred from a derivative dataset (jwengr/So-Fake-Set-Resized-224)"),
    dict(id="sofake_val", role="val", dataset="saberzl/So-Fake-Set", split="train", image_col="image",
         label_col="label", mask_col="mask", label_map="real=real,full_synthetic=full,tampered=edited",
         filter_col="generator", only_values="flux.1-dev", license="see the dataset card",
         schema="UNVERIFIED: inferred from a derivative dataset (jwengr/So-Fake-Set-Resized-224)"),
    dict(id="commfor_train", role="train", dataset="OwensLab/CommunityForensics", split="Systematic",
         image_col="image_data", label_col="label", label_map="0=real,1=full", license="CC BY 4.0 (see the card)",
         schema="columns verified from the dataset card; label 0=real / 1=generated is inferred"),
    dict(id="commfor_commercial", role="train", dataset="OwensLab/CommunityForensics", split="Commercial",
         image_col="image_data", label_col="label", label_map="0=real,1=full", license="CC BY 4.0 (see the card)",
         schema="columns verified from the dataset card; label 0=real / 1=generated is inferred"),
    dict(id="openfake_train", role="train", dataset="ComplexDataLab/OpenFake", config="core", split="train",
         image_col="image", label_col="label", label_map="real=real,fake=full",
         license="CC-BY-SA-4.0; subsets from proprietary generators are non-commercial",
         schema="columns image/prompt/label (string real|fake) from the dataset card"),
    dict(id="openfake_val", role="val", dataset="ComplexDataLab/OpenFake", config="core", split="validation",
         image_col="image", label_col="label", label_map="real=real,fake=full",
         license="CC-BY-SA-4.0; subsets from proprietary generators are non-commercial",
         schema="columns image/prompt/label (string real|fake) from the dataset card"),
    dict(id="openfake_test", role="test", dataset="ComplexDataLab/OpenFake", config="core", split="test",
         image_col="image", label_col="label", label_map="real=real,fake=full",
         license="CC-BY-SA-4.0; subsets from proprietary generators are non-commercial",
         schema="columns from the card; the test split holds out whole generators"),
    dict(id="openfake_reddit_test", role="test", dataset="ComplexDataLab/OpenFake", config="reddit", split="test",
         image_col="image", label_col="label", label_map="real=real,fake=full", license="CC-BY-SA-4.0",
         schema="in-the-wild test set; label column assumed to match the core config"),
    dict(id="sofake_ood_test", role="test", dataset="saberzl/So-Fake-OOD", split="test_image", image_col="image",
         label_col="label", mask_col="mask", label_map="REAL=real,FULL_SYNTHETIC=full,TAMPERED=edited",
         optional=True, license="see the dataset card",
         schema="split is test_image (not test); labels are upper-case REAL/FULL_SYNTHETIC/TAMPERED (checked on a real shard)"),
    dict(id="opensdi_train", role="train", dataset="nebula/OpenSDI_train", split="train", image_col="image",
         label_col="label", mask_col="mask", label_map="0=real,1=edited", optional=True, license="CC BY-SA 4.0",
         schema="UNVERIFIED: the dataset card lists no columns; run `inspect opensdi_train`"),
    dict(id="opensdi_test", role="test", dataset="nebula/OpenSDI_test", split="test", image_col="image",
         label_col="label", mask_col="mask", label_map="0=real,1=edited", optional=True, license="CC BY-SA 4.0",
         schema="UNVERIFIED: the dataset card lists no columns; run `inspect opensdi_test`"),
]

# ----------------------------------------------------------------------------- manual sources
# Put images under data/raw/<id>/<type>/ and masks under data/raw/<id>/<type>_masks/ (matched by file name).
MANUAL = [
    dict(id="casia2", role="train", types=("trad", "real"),
         where="CASIAv2 images + the corrected masks https://github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth "
               "(links: https://scu-zjz.github.io/IMDLBenCo-doc/imdl_data_model_hub/data/IMDLdatasets.html)"),
    dict(id="imd2020", role="train", types=("trad", "real"),
         where="IMD2020, link on the IMDL-BenCo dataset index (URL above)"),
    dict(id="sagid", role="train", types=("edited", "real"), where="SAGI-D: https://mever-team.github.io/SAGI/"),
    dict(id="tgif2", role="train", types=("edited", "real"), where="TGIF2: https://github.com/IDLabMedia/tgif-dataset"),
    dict(id="gim", role="train", types=("edited", "real"), where="GIM: see arXiv:2406.16531 for the code page"),
    dict(id="brgen", role="train", types=("edited", "real"), where="BR-Gen: https://github.com/clpbc/BR-Gen"),
    dict(id="coco_real", role="train", types=("real",), where="COCO / OpenImages / RAISE photos (any folder of real images)"),
    dict(id="cocoglide_test", role="test", types=("edited", "real"), where="CocoGlide: see the TruFor paper's release"),
    dict(id="chameleon_test", role="test", types=("full", "real"), where="Chameleon: see arXiv:2406.19435 (AIDE)"),
    dict(id="wildrf_test", role="test", types=("full", "real"), where="WildRF: see arXiv:2604.27875 references"),
    dict(id="synthbuster_test", role="test", types=("full", "real"), where="Synthbuster: see arXiv:2507.10236 references"),
]

# ----------------------------------------------------------------------------- presets (rows kept per source)
PRESETS = {
    # about 20K training images: enough to check that the pipeline learns on real data
    "laptop": {
        "sidset_train": 6000, "sidset_val": 1000, "sofake_train": 4000, "sofake_val": 500, "commfor_train": 3000,
        "openfake_train": 2000, "openfake_val": 300, "casia2": 1500, "sagid": 1500, "coco_real": 2000,
        "openfake_test": 1500, "sofake_ood_test": 1500, "cocoglide_test": None, "chameleon_test": 2000,
        "wildrf_test": 2000, "synthbuster_test": 2000,
    },
    # about 1.5M training images
    "cluster": {
        "sofake_train": 300000, "commfor_train": 250000, "commfor_commercial": 14918, "sidset_train": 210000,
        "openfake_train": 200000, "opensdi_train": 100000, "gim": 100000, "sagid": None, "tgif2": 80000,
        "brgen": 50000, "casia2": None, "imd2020": None, "coco_real": 150000,
        "sidset_val": 5000, "sofake_val": 5000, "openfake_val": 5000,
        "openfake_test": 20000, "openfake_reddit_test": None, "sofake_ood_test": 20000, "opensdi_test": 20000,
        "cocoglide_test": None, "chameleon_test": None, "wildrf_test": None, "synthbuster_test": None,
    },
}
BY_ID = {s["id"]: dict(s, kind="hf") for s in HF} | {s["id"]: dict(s, kind="manual") for s in MANUAL}


def run_cmd(cmd, log):
    """Run a command, return (ok, last lines of output)."""
    p = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True)
    out = (p.stdout + "\n" + p.stderr).strip().splitlines()
    log.write("$ " + " ".join(str(c) for c in cmd) + "\n" + "\n".join(out) + "\n\n")
    return p.returncode == 0, [l for l in out if l.strip()][-6:]


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def convert_hf(s, cap, out, override, log):
    dataset = override or s["dataset"]
    cmd = [sys.executable, SCRIPTS / "build_manifest.py", "hf", "--dataset", dataset, "--split", s["split"],
           "--image-col", s["image_col"], "--label-col", s["label_col"], "--label-map", s["label_map"],
           "--source", s["id"], "--export-dir", out / "raw" / s["id"], "--out", out / "manifests" / f"{s['id']}.csv",
           "--streaming"]
    for flag, key in (("--config", "config"), ("--mask-col", "mask_col"), ("--filter-col", "filter_col"),
                      ("--only-values", "only_values"), ("--exclude-values", "exclude_values")):
        if s.get(key):
            cmd += [flag, s[key]]
    if cap:
        cmd += ["--limit", cap]
    # Avoid large streaming shuffle buffers (pyarrow offset overflow + long time-to-first-write).
    cmd += ["--buffer", "1"]
    return run_cmd(cmd, log)


def convert_manual(s, cap, out, log):
    raw = out / "raw" / s["id"]
    parts = []
    for t in TYPES:
        folder = raw / t
        if not folder.is_dir():
            continue
        tmp = out / "manifests" / "_parts" / f"{s['id']}_{t}.csv"
        cmd = [sys.executable, SCRIPTS / "build_manifest.py", "folder", "--images", folder, "--type", t,
               "--recursive", "--source", s["id"], "--out", tmp]
        if (raw / f"{t}_masks").is_dir():
            cmd += ["--masks", raw / f"{t}_masks"]
        ok, tail = run_cmd(cmd, log)
        if not ok:
            return False, tail
        parts.append(tmp)
    if not parts:
        return None, [f"nothing at {raw}/<type>/  ({s['where']})"]
    sizes = [len(read_rows(p)) for p in parts]
    caps = [max(1, round(cap * n / sum(sizes))) if cap else n for n in sizes]
    cmd = [sys.executable, SCRIPTS / "merge_manifests.py", "--out", out / "manifests" / f"{s['id']}.csv"]
    cmd += [f"{p}:{c}" for p, c in zip(parts, caps)]
    return run_cmd(cmd, log)


def status_of(s, out):
    if (out / "manifests" / f"{s['id']}.csv").exists():
        return "converted"
    if s["kind"] == "manual":
        return "files present" if any((out / "raw" / s["id"] / t).is_dir() for t in TYPES) else "needs manual download"
    return "will stream from the Hub"


def cmd_list(a):
    out = Path(a.out)
    caps = PRESETS[a.preset]
    print(f"preset {a.preset!r}: {sum(c or 0 for c in caps.values()):,} rows across {len(caps)} sources "
          f"(sources with no cap take everything)\n")
    for role in ("train", "val", "test"):
        print(f"--- {role}")
        for sid, cap in caps.items():
            s = BY_ID[sid]
            if s["role"] != role:
                continue
            cap_txt = f"{cap:,}" if cap else "all"
            print(f"  {sid:22s} {s['kind']:6s} cap {cap_txt:>9s}  [{status_of(s, out)}]")
            if s["kind"] == "hf":
                flag = "  " + ("! " if "UNVERIFIED" in s["schema"] else "")
                print(f"      {s['dataset']}" + (f" [{s['config']}]" if s.get("config") else "") + f" split={s['split']}")
                print(f"     {flag}schema: {s['schema']}; license: {s['license']}")
            else:
                print(f"      get it: {s['where']}")
                print(f"      layout: data/raw/{sid}/<{'|'.join(s['types'])}>/ images, and <type>_masks/ masks by file name")


def cmd_inspect(a):
    s = BY_ID.get(a.source)
    if not s or s["kind"] != "hf":
        raise SystemExit(f"{a.source!r} is not a Hugging Face source; choices: {[k for k, v in BY_ID.items() if v['kind'] == 'hf']}")
    cmd = [sys.executable, SCRIPTS / "build_manifest.py", "inspect", "--dataset", a.override or s["dataset"], "--split", s["split"]]
    if s.get("config"):
        cmd += ["--config", s["config"]]
    sys.exit(subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode)


def merge(inputs, out_csv, log):
    cmd = [sys.executable, SCRIPTS / "merge_manifests.py", "--out", out_csv] + [f"{p}:all" for p in inputs]
    return run_cmd(cmd, log)


def cmd_run(a):
    out = Path(a.out).resolve()
    caps = PRESETS[a.preset]
    ids = [i for i in caps if (not a.only or i in a.only) and i not in (a.skip or [])]
    overrides = dict(kv.split("=", 1) for kv in (a.override or []))
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        cmd_list(argparse.Namespace(preset=a.preset, out=a.out))
        print("\n(dry run: nothing downloaded)")
        return
    results = {}
    with open(out / "prepare_data.log", "a") as log:
        for sid in ids:
            s, cap = BY_ID[sid], caps[sid]
            manifest = out / "manifests" / f"{sid}.csv"
            if manifest.exists() and not a.force:
                results[sid] = {"status": "cached", "rows": len(read_rows(manifest))}
                print(f"[cached ] {sid}: {results[sid]['rows']} rows (use --force to rebuild)")
                continue
            print(f"[working] {sid} ...", flush=True)
            if s["kind"] == "hf":
                ok, tail = convert_hf(s, cap, out, overrides.get(sid), log)
            else:
                ok, tail = convert_manual(s, cap, out, log)
            if ok is None:
                results[sid] = {"status": "missing", "note": tail[-1]}
                print(f"[missing] {sid}: {tail[-1]}")
            elif ok:
                results[sid] = {"status": "ok", "rows": len(read_rows(manifest))}
                print(f"[ok     ] {sid}: {results[sid]['rows']} rows")
            else:
                results[sid] = {"status": "FAILED", "error": tail, "optional": bool(s.get("optional"))}
                print(f"[FAILED ] {sid}:\n           " + "\n           ".join(tail))

        merged = {}
        for role, name in (("train", "train.csv"), ("val", "val.csv")):
            parts = [out / "manifests" / f"{i}.csv" for i in ids
                     if BY_ID[i]["role"] == role and results.get(i, {}).get("status") in ("ok", "cached")]
            if parts:
                ok, tail = merge(parts, out / name, log)
                merged[role] = {"file": name, "ok": ok, "sources": [p.stem for p in parts]}
                print(f"\nmerged {len(parts)} {role} sources -> {out / name}")
                print("  " + tail[-1] if tail else "")
        tests = [i for i in ids if BY_ID[i]["role"] == "test" and results.get(i, {}).get("status") in ("ok", "cached")]
        audit = None
        if "train" in merged:
            ok, tail = run_cmd([sys.executable, SCRIPTS / "audit_bias.py", out / "train.csv"], log)
            audit = tail
            print("\nshortcut audit of train.csv:\n  " + "\n  ".join(tail))
        if "train" in merged and a.with_vae:
            print("\nmaking VAE copies of the real images (needs diffusers and the VAE weights from the Hub) ...")
            ok, tail = run_cmd([sys.executable, SCRIPTS / "make_vae_recon.py", "--manifest", out / "train.csv", "--out-dir",
                                out / "vae_recon", "--out-manifest", out / "train_alts.csv", "--vaes", "sd15", "sdxl",
                                # laptop crops are <=384 px, so a 512 px center crop is enough and ~4x faster
                                "--max-side", a.vae_max_side if a.vae_max_side is not None
                                else "512" if a.preset == "laptop" else "1024",
                                "--max-real", a.vae_max_real or 0], log)
            print("  " + ("done" if ok else "FAILED: " + " | ".join(tail[-2:])))
            merged["train"]["vae_copies"] = ok

    summary = {"preset": a.preset, "sources": results, "merged": merged, "test_manifests": tests, "audit": audit}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if "train" in merged:
        use_alts = merged["train"].get("vae_copies")
        base = a.base_config or str(ROOT / "configs" / ("laptop.yaml" if a.preset == "laptop" else "default.yaml"))
        cfg = {"base": str(Path(base).resolve()),
               "data": {"train_manifest": os.path.relpath(out / ("train_alts.csv" if use_alts else "train.csv"), ROOT),
                        "val_manifest": os.path.relpath(out / "val.csv", ROOT)} if "val" in merged else
               {"train_manifest": os.path.relpath(out / "train.csv", ROOT)},
               "train": {"out_dir": f"runs/{a.preset}"}}
        cfg_path = Path(a.config_out) if a.config_out else ROOT / "configs" / f"real_{a.preset}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"\nwrote {cfg_path}; test manifests: {tests or 'none yet'}")
    failed = [k for k, v in results.items() if v["status"] == "FAILED" and not v.get("optional")]
    missing = [k for k, v in results.items() if v["status"] == "missing"]
    print("\nsummary:", {k: v["status"] for k, v in results.items()})
    if missing:
        print("manual downloads still needed (run `list` for the layout):", ", ".join(missing))
    if failed:
        print("FAILED (see data/prepare_data.log; try `inspect <id>` for schema problems):", ", ".join(failed))
    if "train" not in merged:
        raise SystemExit("no training data was produced")
    if "val" not in merged:
        print("WARNING: no validation manifest was produced; train.py and calibrate.py need one")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "run"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=sorted(PRESETS), default="laptop")
        p.add_argument("--out", default="data")
    i = sub.add_parser("inspect")
    i.add_argument("source")
    i.add_argument("--override", help="a local save_to_disk folder instead of the Hub dataset")
    r = sub.choices["run"]
    r.add_argument("--only", nargs="+", help="only these source ids")
    r.add_argument("--skip", nargs="+", help="skip these source ids")
    r.add_argument("--force", action="store_true", help="rebuild manifests that already exist")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--base-config", help="config the generated one builds on (default laptop.yaml / default.yaml)")
    r.add_argument("--config-out", help="where to write the training config (default configs/real_<preset>.yaml)")
    r.add_argument("--with-vae", action="store_true", help="also make VAE reconstructions of the real images (needs diffusers)")
    r.add_argument("--vae-max-side", type=int, help="center-crop images above this size for the VAE copies "
                   "(0 = full size; default 512 for laptop, 1024 otherwise)")
    r.add_argument("--vae-max-real", type=int, help="VAE copies for at most this many real images (saves disk)")
    r.add_argument("--override", nargs="+", metavar="ID=PATH", help="read a source from a local folder (tests, mirrors)")
    a = ap.parse_args()
    {"list": cmd_list, "inspect": cmd_inspect, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
