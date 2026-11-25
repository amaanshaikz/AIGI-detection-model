"""Runs every part of the codebase on CPU with a tiny random backbone and toy images.
These tests check wiring and data rules, not accuracy.

    pytest -q
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aigi.config import load_config  # noqa: E402
from aigi.data import ForensicDataset, soft_edge_target  # noqa: E402
from aigi.model import AIGIModel  # noqa: E402


def _img(rng, h, w):
    base = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 3)
    return np.clip(base.astype(int) + rng.integers(-6, 7, (h, w, 3)), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """Writes a few images of every type plus train/val manifests and a fingerprint pairs file."""
    d = tmp_path_factory.mktemp("toy")
    rng = np.random.default_rng(0)
    rows, pairs = [], []
    for i in range(6):
        real = _img(rng, 120, 160)
        cv2.imwrite(str(d / f"real{i}.png"), real)
        cv2.imwrite(str(d / f"real{i}_vae.png"), cv2.GaussianBlur(real, (3, 3), 0))
        rows.append({"path": f"real{i}.png", "type": "real", "mask": "", "alts": f"real{i}_vae.png"})

        full = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
        cv2.imwrite(str(d / f"full{i}.png"), full)
        rows.append({"path": f"full{i}.png", "type": "full", "mask": "", "alts": ""})

        for kind in ("edited", "trad"):
            img, mask = real.copy(), np.zeros((120, 160), np.uint8)
            mask[30:90, 40:120] = 255
            img[mask > 0] = (rng.random(((mask > 0).sum(), 3)) * 255).astype(np.uint8)
            cv2.imwrite(str(d / f"{kind}{i}.png"), img)
            cv2.imwrite(str(d / f"{kind}{i}_mask.png"), mask)
            rows.append({"path": f"{kind}{i}.png", "type": kind, "mask": f"{kind}{i}_mask.png", "alts": ""})

        pairs.append({"a": f"real{i}.png", "b": f"real{i}_vae.png", "mask": "", "category": "real",
                      "generator": "real"})
        pairs.append({"a": f"full{i}.png", "b": f"edited{i}.png", "mask": f"edited{i}_mask.png",
                      "category": "gen", "generator": "toygen"})

    for name, data, fields in (("train.csv", rows, ["path", "type", "mask", "alts"]),
                               ("val.csv", rows, ["path", "type", "mask", "alts"]),
                               ("pairs.csv", pairs, ["a", "b", "mask", "category", "generator"])):
        with open(d / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    big = _img(rng, 200, 300)  # larger than one 128 px tile -> exercises tiling
    cv2.imwrite(str(d / "big.png"), big)
    return d


def tiny_cfg(tmp, **model):
    cfg = {"base": str(ROOT / "configs/tiny.yaml"),
           "data": {"train_manifest": str(tmp / "train.csv"), "val_manifest": str(tmp / "val.csv")},
           "train": {"out_dir": str(tmp / "run")}, "model": model}
    path = tmp / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def test_model_shapes_and_frozen_parts():
    cfg = load_config(str(ROOT / "configs/tiny.yaml"))
    model = AIGIModel(cfg).train()
    out = model(torch.rand(2, 3, 64, 96))
    assert out["mask"].shape == (2, 1, 64, 96)
    assert out["coarse"].shape == (2, 1, 4, 6)
    assert set(out) == {"p_global", "det_logit", "mac_feat", "coarse", "mask_logits", "mask", "score"}
    assert not hasattr(model, "type_head") and not hasattr(model, "mac_heads")  # one MAC head, no type head
    assert torch.all(out["score"] >= out["p_global"])  # the score can only be raised by the mask
    sum(v.sum() if not isinstance(v, list) else sum(x.sum() for x in v) for v in out.values()).backward()
    for frozen in (model.fingerprint, model.noiseprint, model.edge_prior):
        assert all(p.grad is None for p in frozen.parameters())
        assert not frozen.training  # BatchNorm stats stay fixed
    # full_finetune mode: the whole random backbone trains, except mask_token (unused in this forward pass)
    bb = [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad and "mask_token" not in n]
    assert bb and all(p.grad is not None for n, p in bb), [n for n, p in bb if p.grad is None]
    patch_embed = model.backbone.vit.embeddings.patch_embeddings
    assert any(p.requires_grad for p in patch_embed.parameters()), \
        "a random (untrained) backbone must not freeze its patch embedding"


def test_crop_labels_follow_pixels(toy):
    cfg = load_config(str(tiny_cfg(toy)))
    data = ForensicDataset(str(toy / "train.csv"), cfg, train=False)  # center crops
    by_type = {r["type"]: i for i, r in reversed(list(enumerate(data.rows)))}
    full = data[(by_type["full"], 64, 1)]
    assert full["label"] == 1 and full["mask"].min() == 1 and full["edge"].max() == 0
    real = data[(by_type["real"], 64, 1)]
    assert real["label"] == 0 and real["mask"].max() == 0
    edited = data[(by_type["edited"], 64, 1)]  # center crop lies inside the edit
    assert edited["label"] == 1 and "type" not in edited
    m = np.zeros((120, 160), np.uint8)
    m[:10, :10] = 255
    cv2.imwrite(str(toy / "corner_mask.png"), m)
    data.rows[by_type["edited"]]["mask"] = str(toy / "corner_mask.png")
    missed = data[(by_type["edited"], 64, 1)]  # the edit is outside the crop -> the crop is real
    assert missed["label"] == 0
    padded = data[(by_type["real"], 160, 1)]  # crop taller than the image: padded, not upscaled
    assert padded["valid"].shape == (1, 160, 160) and padded["valid"].min() == 0


def test_soft_edge_target_band():
    m = np.zeros((160, 160), np.uint8)
    m[20:140, 20:140] = 1
    e = soft_edge_target(m)
    assert e.max() == pytest.approx(1, abs=1e-4)
    assert e[80, 80] < 0.05 and e[20, 80] > 0.5  # high on the boundary, ~0 deep inside


def test_full_pipeline(toy):
    run("scripts/pretrain_edge.py", "--config", tiny_cfg(toy), "--manifest", toy / "train.csv",
        "--out", toy / "edge.pt", "--epochs", "1", "--batch-size", "2")
    run("scripts/pretrain_fingerprint.py", "--pairs", toy / "pairs.csv", "--out", toy / "fp.pt",
        "--epochs", "1", "--batch-size", "8", "--queue", "64", "--topk", "8", "--workers", "0")
    cfg_path = tiny_cfg(toy, fingerprint_ch=64, fingerprint_ckpt=str(toy / "fp.pt"),
                        edge_prior_ckpt=str(toy / "edge.pt"))
    run("scripts/train.py", "--config", cfg_path)
    ckpt = toy / "run/best.pt"
    assert ckpt.exists()
    run("scripts/train.py", "--config", cfg_path, "--resume", toy / "run/last.pt")  # resume works
    run("scripts/calibrate.py", "--ckpt", ckpt, "--manifest", toy / "val.csv")
    th = json.loads((toy / "run/thresholds.json").read_text())
    assert 0 < th["det"] < 1 and 0 < th["mask"] < 1
    run("scripts/calibrate.py", "--ckpt", ckpt, "--manifest", toy / "val.csv",
        "--thresholds", toy / "run/thresholds.json", "--level", "3")
    run("scripts/report.py", "--ckpt", ckpt, "--manifest", toy / "val.csv", "--out", toy / "report",
        "--levels", "2")
    for name in ("report.html", "gallery.png", "robustness.png", "results.json"):
        assert (toy / "report" / name).exists(), name
    out = subprocess.run([sys.executable, "scripts/infer.py", "--ckpt", str(ckpt), "--thresholds",
                          str(toy / "run/thresholds.json"), "--out", str(toy / "pred"), str(toy / "big.png")],
                         check=True, cwd=ROOT, capture_output=True, text=True).stdout
    result = json.loads(out.strip().splitlines()[-1])
    mask = cv2.imread(result["mask"], cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (200, 300)  # full native resolution, no downscaling


def test_demo_data_generator(tmp_path):
    """Demo dataset: right shapes and counts, one lossless format, masks only for partial edits,
    the held-out generator style only in test_unseen, and a `method` column for the report."""
    run("scripts/make_demo_data.py", "--out", tmp_path, "--n-train", "40", "--n-val", "16", "--n-test", "16",
        "--n-unseen", "16")
    for split in ("train", "val", "test", "test_unseen"):
        with open(tmp_path / f"{split}.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) >= 16 and {r["type"] for r in rows} == {"real", "full", "edited", "trad"}
        for r in rows:
            img = cv2.imread(str(tmp_path / r["path"]))
            assert img.shape == (128, 192, 3) and r["path"].endswith(".png") and r["method"]  # one format for all
            if r["type"] in ("edited", "trad"):
                mask = cv2.imread(str(tmp_path / r["mask"]), cv2.IMREAD_GRAYSCALE)
                assert mask.shape == (128, 192) and 0.03 < (mask > 127).mean() < 0.5
            else:
                assert r["mask"] == ""
        has_c = any("_C" in r["path"] for r in rows)
        assert has_c == (split == "test_unseen")  # generator style C never appears outside the unseen split
    assert (tmp_path / "preview.png").exists() and (tmp_path / "fp_pairs.csv").exists()


def test_dataset_tools(tmp_path):
    """build_manifest (folder + Hugging Face modes), merge_manifests, and audit_bias on a planted bias."""
    rng = np.random.default_rng(0)
    (tmp_path / "tp").mkdir(), (tmp_path / "gt").mkdir(), (tmp_path / "au").mkdir()
    for i in range(12):
        img = _img(rng, 96, 128)
        cv2.imwrite(str(tmp_path / "au" / f"Au_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])  # reals: JPEG
        m = np.zeros((96, 128), np.uint8)
        m[20:60, 30:90] = 255
        cv2.imwrite(str(tmp_path / "tp" / f"Tp_{i}.png"), img)                                   # fakes: PNG
        cv2.imwrite(str(tmp_path / "gt" / f"Tp_{i}_gt.png"), m)
    cv2.imwrite(str(tmp_path / "tp" / "Tp_nomask.png"), _img(rng, 96, 128))  # no mask -> must be skipped
    run("scripts/build_manifest.py", "folder", "--images", tmp_path / "tp", "--masks", tmp_path / "gt",
        "--mask-suffix", "_gt", "--type", "trad", "--source", "tp", "--out", tmp_path / "m" / "tp.csv")
    run("scripts/build_manifest.py", "folder", "--images", tmp_path / "au", "--type", "real", "--source", "au",
        "--out", tmp_path / "m" / "au.csv")
    datasets = pytest.importorskip("datasets")
    ds = datasets.Dataset.from_dict({"image": [str(tmp_path / "au" / "Au_0.jpg"), str(tmp_path / "tp" / "Tp_0.png")],
                                     "mask": [None, str(tmp_path / "gt" / "Tp_0_gt.png")], "label": [0, 2]})
    ds.cast_column("image", datasets.Image()).cast_column("mask", datasets.Image()).save_to_disk(str(tmp_path / "hf"))
    run("scripts/build_manifest.py", "hf", "--dataset", tmp_path / "hf", "--label-map", "0=real,2=edited",
        "--mask-col", "mask", "--source", "hf", "--export-dir", tmp_path / "hf_out", "--out", tmp_path / "m" / "hf.csv")
    assert list((tmp_path / "hf_out" / "images").glob("*.jpg"))  # original bytes kept: the JPEG stays a JPEG
    run("scripts/build_manifest.py", "hf", "--dataset", tmp_path / "hf", "--label-map", "0=real,2=edited",
        "--mask-col", "mask", "--source", "hfs", "--export-dir", tmp_path / "hf_stream", "--out",
        tmp_path / "m_stream.csv", "--streaming", "--limit", "1", "--buffer", "4")
    with open(tmp_path / "m_stream.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 1  # streaming honours --limit
    run("scripts/merge_manifests.py", "--out", tmp_path / "train.csv", f"{tmp_path / 'm' / 'tp.csv'}:all",
        f"{tmp_path / 'm' / 'au.csv'}:10", f"{tmp_path / 'm' / 'hf.csv'}:all")
    with open(tmp_path / "train.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12 + 10 + 2 and all(r["mask"] for r in rows if r["type"] in ("trad", "edited"))
    for r in rows:  # every path resolves from the merged manifest's folder
        assert (tmp_path / r["path"]).exists() and (not r["mask"] or (tmp_path / r["mask"]).exists())
    out = subprocess.run([sys.executable, "scripts/audit_bias.py", str(tmp_path / "train.csv")],
                         check=True, cwd=ROOT, capture_output=True, text=True).stdout
    assert "WARNING" in out  # JPEG reals vs PNG fakes is exactly the shortcut the audit must catch


def test_prepare_data(tmp_path):
    """prepare_data end to end on local stand-ins shaped like the real datasets: an int-label dataset with masks
    (SID-Set), a bytes column (Community Forensics), string labels with a held-out generator (So-Fake-Set), a
    manual folder source, a missing manual source and a source whose labels do not match (must fail loudly)."""
    datasets = pytest.importorskip("datasets")
    rng = np.random.default_rng(0)
    img_dir = tmp_path / "src"
    img_dir.mkdir()

    def make_image(name, jpeg=False):
        p = img_dir / (name + (".jpg" if jpeg else ".png"))
        cv2.imwrite(str(p), _img(rng, 96, 128), [cv2.IMWRITE_JPEG_QUALITY, 90] if jpeg else [])
        return str(p)

    mask_path = img_dir / "m.png"
    m = np.zeros((96, 128), np.uint8)
    m[20:60, 30:90] = 255
    cv2.imwrite(str(mask_path), m)
    Image, N = datasets.Image(), 12

    sid = datasets.Dataset.from_dict({
        "image": [make_image(f"sid{i}") for i in range(N)], "label": [i % 3 for i in range(N)],
        "mask": [str(mask_path) if i % 3 == 2 else None for i in range(N)]})
    sid.cast_column("image", Image).cast_column("mask", Image).save_to_disk(str(tmp_path / "sid"))
    gens = ["sdxl", "flux.1-dev"]
    sofake = datasets.Dataset.from_dict({
        "image": [make_image(f"sf{i}") for i in range(N)], "label": ["real", "full_synthetic", "tampered"] * 4,
        "mask": [str(mask_path) if i % 3 == 2 else None for i in range(N)], "generator": [gens[i % 2] for i in range(N)]})
    sofake.cast_column("image", Image).cast_column("mask", Image).save_to_disk(str(tmp_path / "sofake"))
    commfor = datasets.Dataset.from_dict({
        "image_data": [open(make_image(f"cf{i}"), "rb").read() for i in range(N)], "label": [i % 2 for i in range(N)]})
    commfor.save_to_disk(str(tmp_path / "commfor"))
    openfake = datasets.Dataset.from_dict({
        "image": [make_image(f"of{i}", jpeg=True) for i in range(N)], "label": ["real", "fake"] * 6,
        "prompt": ["p"] * N, "model": ["m"] * N})
    openfake.cast_column("image", Image).save_to_disk(str(tmp_path / "openfake"))

    raw = tmp_path / "data" / "raw" / "casia2"  # a manual source in the documented layout
    for d in ("trad", "trad_masks", "real"):
        (raw / d).mkdir(parents=True)
    for i in range(6):
        cv2.imwrite(str(raw / "trad" / f"Tp_{i}.png"), _img(rng, 96, 128))
        cv2.imwrite(str(raw / "trad_masks" / f"Tp_{i}_gt.png"), m)
        cv2.imwrite(str(raw / "real" / f"Au_{i}.png"), _img(rng, 96, 128))

    cfg_out = tmp_path / "real.yaml"
    ids = ["sidset_train", "sidset_val", "sofake_train", "sofake_val", "commfor_train", "openfake_train",
           "casia2", "sagid", "openfake_test"]
    override = [f"sidset_train={tmp_path / 'sid'}", f"sidset_val={tmp_path / 'sid'}",
                f"sofake_train={tmp_path / 'sofake'}", f"sofake_val={tmp_path / 'sofake'}",
                f"commfor_train={tmp_path / 'commfor'}", f"openfake_train={tmp_path / 'openfake'}",
                f"openfake_test={tmp_path / 'sid'}"]  # wrong schema on purpose: labels do not match the label map
    proc = subprocess.run([sys.executable, "scripts/prepare_data.py", "run", "--preset", "laptop", "--out",
                           str(tmp_path / "data"), "--config-out", str(cfg_out), "--only", *ids, "--override", *override],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((tmp_path / "data" / "summary.json").read_text())
    st = {k: v["status"] for k, v in summary["sources"].items()}
    assert st["casia2"] == "ok" and st["sagid"] == "missing" and st["openfake_test"] == "FAILED", st
    assert all(st[i] == "ok" for i in ("sidset_train", "sofake_train", "sofake_val", "commfor_train", "openfake_train"))
    assert "label" in " ".join(summary["sources"]["openfake_test"]["error"]).lower()  # says WHY it failed
    rows = {i: list(csv.DictReader(open(tmp_path / "data" / "manifests" / f"{i}.csv", newline=""))) for i in
            ("sofake_train", "sofake_val", "commfor_train", "openfake_train", "casia2")}
    assert len(rows["sofake_train"]) == 6 and len(rows["sofake_val"]) == 6   # flux.1-dev held out of training
    assert {r["type"] for r in rows["commfor_train"]} == {"real", "full"}      # bytes column converted
    assert {r["type"] for r in rows["openfake_train"]} == {"real", "full"}
    assert {r["type"] for r in rows["casia2"]} == {"trad", "real"}
    assert any(p.suffix == ".jpg" for p in (tmp_path / "data" / "raw" / "openfake_train" / "images").iterdir())  # bytes kept
    train = list(csv.DictReader(open(tmp_path / "data" / "train.csv", newline="")))
    assert {r["type"] for r in train} == {"real", "full", "edited", "trad"}
    assert all(r["mask"] for r in train if r["type"] in ("edited", "trad"))
    for r in train:  # every path resolves from the merged manifest's folder
        assert (tmp_path / "data" / r["path"]).exists() and (not r["mask"] or (tmp_path / "data" / r["mask"]).exists())
    assert summary["audit"] and (tmp_path / "data" / "val.csv").exists()
    cfg = load_config(str(cfg_out))  # the generated config loads and points at the merged manifests
    assert cfg["data"]["train_manifest"].endswith("train.csv") and cfg["train"]["out_dir"] == "runs/laptop"
    again = subprocess.run([sys.executable, "scripts/prepare_data.py", "run", "--preset", "laptop", "--out",
                            str(tmp_path / "data"), "--config-out", str(cfg_out), "--only", *ids, "--override", *override],
                           cwd=ROOT, capture_output=True, text=True)
    assert "[cached ]" in again.stdout  # a rerun resumes instead of downloading again
    listing = subprocess.run([sys.executable, "scripts/prepare_data.py", "list", "--preset", "cluster"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
    assert "sofake_train" in listing and "UNVERIFIED" in listing


def _import_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


def test_noiseprint_trainer(tmp_path):
    """Camera groups come from EXIF; without EXIF `auto` falls back to same-photo labels and `exif` refuses."""
    from PIL import Image
    from aigi.forensic import DnCNN
    rng = np.random.default_rng(0)
    rows_exif, rows_plain = [], []
    for cam in range(4):
        for j in range(10):
            ex = Image.Exif()
            ex[0x010F], ex[0x0110] = f"Brand{cam}", f"Model{cam}"
            p = tmp_path / f"c{cam}_{j}.png"
            Image.fromarray(np.clip(_img(rng, 96, 96) + cam * 3, 0, 255).astype(np.uint8)).save(p, exif=ex)
            rows_exif.append({"path": p.name, "type": "real", "mask": "", "alts": "", "method": "x"})
    for j in range(12):
        cv2.imwrite(str(tmp_path / f"plain{j}.png"), _img(rng, 96, 96))
        rows_plain.append({"path": f"plain{j}.png", "type": "real", "mask": "", "alts": "", "method": "x"})
    for name, rows in (("exif.csv", rows_exif), ("plain.csv", rows_plain)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "type", "mask", "alts", "method"])
            w.writeheader()
            w.writerows(rows)
    base = ["scripts/pretrain_noiseprint.py", "--steps", "12", "--groups", "2", "--per-group", "4", "--width", "8",
            "--depth", "4", "--workers", "0", "--min-images", "8"]

    def go(manifest, out, *extra):
        return subprocess.run([sys.executable, *base, "--manifest", str(tmp_path / manifest), "--out", str(tmp_path / out),
                               *extra], cwd=ROOT, capture_output=True, text=True)

    r = go("exif.csv", "np_exif.pt", "--labels", "exif")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "EXIF: 4 camera models" in r.stdout and "labels: exif" in r.stdout
    DnCNN(out_channels=1, width=8, depth=4).load_state_dict(torch.load(tmp_path / "np_exif.pt"))  # strict: right shape
    r = go("plain.csv", "np_plain.pt", "--labels", "auto")
    assert r.returncode == 0 and "falling back" in r.stdout and "labels: image" in r.stdout, r.stdout + r.stderr
    r = go("plain.csv", "np_none.pt", "--labels", "exif")
    assert r.returncode != 0 and "EXIF" in (r.stdout + r.stderr) and not (tmp_path / "np_none.pt").exists()


def test_fingerprint_pairs_and_trainer(tmp_path):
    """build_fp_pairs: real / full give one pair, edited gives a gen pair inside the mask and a real pair outside;
    the trainer consumes the pairs. Also checks the real-VAE path with a tiny random AutoencoderKL."""
    from aigi.forensic import DnCNN
    rng = np.random.default_rng(0)
    rows = []
    mask = np.zeros((256, 256), np.uint8)
    mask[10:90, 10:90] = 255
    cv2.imwrite(str(tmp_path / "mask.png"), mask)
    for i in range(6):
        for typ in ("real", "full", "edited", "trad"):
            cv2.imwrite(str(tmp_path / f"{typ}{i}.png"), _img(rng, 256, 256))
            rows.append({"path": f"{typ}{i}.png", "type": typ, "mask": "mask.png" if typ in ("edited", "trad") else "",
                         "alts": "", "method": f"src_{typ}"})
    with open(tmp_path / "m.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "type", "mask", "alts", "method"])
        w.writeheader()
        w.writerows(rows)
    run("scripts/build_fp_pairs.py", "--manifest", tmp_path / "m.csv", "--out", tmp_path / "pairs", "--n", "20",
        "--crop", "192", "--vae", "pseudo")
    pairs = list(csv.DictReader(open(tmp_path / "pairs" / "pairs.csv", newline="")))
    cats = {c: [p for p in pairs if p["category"] == c] for c in ("real", "gen")}
    assert cats["real"] and cats["gen"]
    masked = [p for p in pairs if p["mask"]]
    assert masked and {p["category"] for p in masked} == {"real", "gen"}   # edited rows give BOTH categories
    assert not any(p["generator"].startswith("src_trad") for p in pairs)    # classic splices are skipped
    assert {p["generator"] for p in cats["real"]} == {"real"}
    for p in pairs:
        a, b = (cv2.imread(str(tmp_path / "pairs" / p[k])) for k in ("a", "b"))
        assert a.shape == b.shape == (192, 192, 3)
    diffusers = pytest.importorskip("diffusers")
    mvr = _import_script("make_vae_recon")
    vae = diffusers.AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 2,
                                  up_block_types=("UpDecoderBlock2D",) * 2, block_out_channels=(16, 32),
                                  latent_channels=4, layers_per_block=1, norm_num_groups=8).eval()
    fp = _import_script("build_fp_pairs")
    fp.build_pairs(fp.read_manifest(str(tmp_path / "m.csv")), tmp_path / "pairs_vae", 12, 192,
                   [lambda img: mvr.reconstruct(vae, img, torch.device("cpu"))])
    assert (tmp_path / "pairs_vae" / "pairs.csv").exists()
    run("scripts/pretrain_fingerprint.py", "--pairs", tmp_path / "pairs" / "pairs.csv", "--out", tmp_path / "fp.pt",
        "--width", "8", "--depth", "4", "--out-ch", "8", "--epochs", "1", "--batch-size", "16", "--queue", "64",
        "--topk", "16", "--workers", "0")
    DnCNN(out_channels=8, width=8, depth=4).load_state_dict(torch.load(tmp_path / "fp.pt"))


def test_convert_noiseprint(tmp_path):
    """A state dict in the published Noiseprint (PyTorch port) layout converts to a DnCNN that gives the same output
    as Noiseprint's own computation on a gray image. (Also checked once on the real qf101 weights against the port's
    original network class: max difference 4e-6.)"""
    from aigi.forensic import DnCNN
    depth, width = 5, 8
    g = torch.Generator().manual_seed(0)
    sd = {"conv_layers.0.0.weight": 0.2 * torch.randn(width, 1, 3, 3, generator=g), "conv_layers.0.0.bias": 0.1 * torch.randn(width, generator=g)}
    for i in range(1, depth - 1):
        sd[f"conv_layers.{i}.0.weight"] = 0.1 * torch.randn(width, width, 3, 3, generator=g)
        sd[f"conv_layers.{i}.1.gamma"] = 0.5 + torch.rand(width, generator=g)
        sd[f"conv_layers.{i}.1.moving_mean"] = 0.1 * torch.randn(width, generator=g)
        sd[f"conv_layers.{i}.1.moving_variance"] = 0.5 + torch.rand(width, generator=g)
        sd[f"conv_layers.{i}.2.bias"] = 0.1 * torch.randn(width, generator=g)
    sd[f"conv_layers.{depth - 1}.0.weight"] = 0.2 * torch.randn(1, width, 3, 3, generator=g)
    sd[f"conv_layers.{depth - 1}.0.bias"] = 0.1 * torch.randn(1, generator=g)
    torch.save(sd, tmp_path / "src.pth")
    proc = subprocess.run([sys.executable, "scripts/convert_noiseprint.py", "--src", str(tmp_path / "src.pth"),
                           "--out", str(tmp_path / "np.pt")], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    net = DnCNN(out_channels=1, width=width, depth=depth)
    net.load_state_dict(torch.load(tmp_path / "np.pt"))  # strict
    net.eval()
    conv = _import_script("convert_noiseprint")
    x = torch.rand(1, 3, 40, 40)
    with torch.no_grad():
        assert (net(x) - conv.reference_forward(sd, depth, x)).abs().max() < 1e-4
    torch.save({"weights": torch.zeros(3)}, tmp_path / "bad.pth")  # not a Noiseprint file: refuse, write nothing
    bad = subprocess.run([sys.executable, "scripts/convert_noiseprint.py", "--src", str(tmp_path / "bad.pth"),
                          "--out", str(tmp_path / "bad.pt")], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0 and not (tmp_path / "bad.pt").exists()


def test_run_all(tmp_path):
    """run_all end to end on local stand-ins with the tiny random backbone, ALL forensic stages on (pseudo VAE):
    data -> edge prior -> fingerprint -> noise print -> train -> calibrate -> one report per test manifest."""
    datasets = pytest.importorskip("datasets")
    rng = np.random.default_rng(1)
    src = tmp_path / "src"
    src.mkdir()
    m = np.zeros((256, 256), np.uint8)
    m[40:150, 40:150] = 255
    cv2.imwrite(str(src / "m.png"), m)

    def sid_like(n, name):
        paths = []
        for i in range(n):
            paths.append(str(src / f"{name}{i}.png"))
            cv2.imwrite(paths[-1], _img(rng, 256, 256))
        ds = datasets.Dataset.from_dict({"image": paths, "label": [i % 3 for i in range(n)],
                                         "mask": [str(src / "m.png") if i % 3 == 2 else None for i in range(n)]})
        ds.cast_column("image", datasets.Image()).cast_column("mask", datasets.Image()).save_to_disk(str(tmp_path / name))

    sid_like(18, "train_ds")
    sid_like(12, "val_ds")
    paths = []  # an OpenFake-like test set: string labels, no masks
    for i in range(12):
        paths.append(str(src / f"t{i}.png"))
        cv2.imwrite(paths[-1], _img(rng, 256, 256))
    datasets.Dataset.from_dict({"image": paths, "label": ["real", "fake"] * 6}).cast_column(
        "image", datasets.Image()).save_to_disk(str(tmp_path / "test_ds"))
    base_cfg = tmp_path / "base.yaml"  # tiny backbone and small forensic CNNs so every stage runs in seconds
    base_cfg.write_text(yaml.safe_dump({"base": str(ROOT / "configs/tiny.yaml"),
                                        "model": {"forensic_width": 8, "forensic_depth": 4}}))
    data = tmp_path / "data"
    proc = subprocess.run([sys.executable, "scripts/run_all.py", "--preset", "laptop", "--data", str(data),
                           "--base-config", str(base_cfg), "--epochs", "1", "--edge-epochs", "1", "--edge-batch", "4",
                           "--vae", "pseudo", "--fp-pairs", "24", "--fp-crop", "192", "--fp-epochs", "1",
                           "--fp-batch", "16", "--fp-queue", "64", "--fp-topk", "16", "--np-steps", "10",
                           "--np-groups", "2", "--np-per-group", "4", "--report-levels", "2",
                           "--only", "sidset_train", "sidset_val", "openfake_test", "--override",
                           f"sidset_train={tmp_path / 'train_ds'}", f"sidset_val={tmp_path / 'val_ds'}",
                           f"openfake_test={tmp_path / 'test_ds'}"],
                          cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
    assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-1500:]
    assert "RANDOM frozen" not in proc.stdout  # all three forensic CNNs were trained and used
    run_cfg = yaml.safe_load((ROOT / "runs/laptop/run_config.yaml").read_text())
    assert set(run_cfg["model"]) == {"edge_prior_ckpt", "fingerprint_ckpt", "noiseprint_ckpt"}
    for f in ("train.csv", "val.csv", "summary.json"):
        assert (data / f).exists(), f
    assert (ROOT / "runs/laptop/best.pt").exists() and (ROOT / "runs/laptop/thresholds.json").exists()
    assert (ROOT / "report/openfake_test/report.html").exists()
