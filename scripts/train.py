"""Stages 2-4: joint training with the degradation curriculum, EMA weights, per-epoch validation
on held-out generators (clean + degraded).

    python scripts/train.py --config configs/default.yaml
"""
import argparse
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.config import load_config  # noqa: E402
from aigi.data import CropBatchSampler, ForensicDataset, describe_mix, sample_weights  # noqa: E402
from aigi.losses import total_loss  # noqa: E402
from aigi.model import AIGIModel  # noqa: E402


class EMA:
    """Exponential moving average of the trainable weights only."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach(), 1 - self.decay)

    @contextmanager
    def applied(self, model):
        """Temporarily swap the EMA weights into the model."""
        params = dict(model.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.shadow}
        with torch.no_grad():
            for n, v in self.shadow.items():
                params[n].copy_(v)
        try:
            yield
        finally:
            with torch.no_grad():
                for n, v in backup.items():
                    params[n].copy_(v)


def pixel_f1(prob, mask, valid, thr=0.5):
    pred = (prob >= thr).float() * valid
    tp = (pred * mask).sum((1, 2, 3))
    return (2 * tp / (pred.sum((1, 2, 3)) + (mask * valid).sum((1, 2, 3)) + 1e-6)).cpu()


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    scores, labels, f1s = [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(batch["image"])
        scores.append(out["score"].float().cpu())
        labels.append(batch["label"].cpu())
        has_region = (batch["label"] > 0) & (batch["mask"].mean((1, 2, 3)) < 0.99)  # partial edits only
        if has_region.any():
            f1s.append(pixel_f1(out["mask"].float(), batch["mask"], batch["valid"])[has_region.cpu()])
    model.train()
    s, y = torch.cat(scores).numpy(), torch.cat(labels).numpy()
    auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")
    f1 = torch.cat(f1s).mean().item() if f1s else float("nan")
    return auc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", help="path to a last.pt to continue from")
    ap.add_argument("--epochs", type=int, help="override train.epochs (for quick runs)")
    ap.add_argument("--run-epochs", type=int, help="stop after this many epochs in THIS run (the schedule still spans "
                    "train.epochs); continue later with --resume. Useful for job time limits")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    t, d = cfg["train"], cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and t["amp"]
    out_dir = Path(t["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = ForensicDataset(d["train_manifest"], cfg, train=True)
    weights = sample_weights(train_set.rows, d.get("type_weights"), d.get("source_power", 0.5))
    print("training mix (expected share of batches):", describe_mix(train_set.rows, weights))
    sampler = CropBatchSampler(len(train_set), t["batch_size"], d["crop_sizes"], t["curriculum"], weights=weights)
    train_loader = DataLoader(train_set, batch_sampler=sampler, num_workers=d["num_workers"],
                              pin_memory=device.type == "cuda")
    val_set = ForensicDataset(d["val_manifest"], cfg, train=False)
    val_size = min(d["crop_sizes"][len(d["crop_sizes"]) // 2], 512)
    val_loader = DataLoader(val_set, batch_sampler=CropBatchSampler(
        len(val_set), t["batch_size"], [val_size], [[0, 3]], shuffle=False), num_workers=d["num_workers"])

    model = AIGIModel(cfg).to(device).train()
    supcon_proj = nn.Sequential(nn.Linear(model.mac_head.mlp[0].in_features, 256), nn.ReLU(),
                                nn.Linear(256, 128)).to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(supcon_proj.parameters())
    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = len(sampler)
    total, warm = t["epochs"] * steps_per_epoch, t["warmup_epochs"] * steps_per_epoch

    def lr_factor(step):  # linear warm-up, then cosine decay (MICV)
        if step < warm:
            return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    ema = EMA(model, t["ema_decay"])
    start_epoch, best = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        supcon_proj.load_state_dict(ck["supcon_proj"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        start_epoch, best = ck["epoch"] + 1, ck["best"]
    stop_epoch = start_epoch + args.run_epochs if args.run_epochs else t["epochs"]

    epoch = start_epoch - 1
    history = out_dir / "history.csv"  # one row per epoch: handy for plotting training curves
    if not (args.resume and history.exists()):
        history.write_text("epoch,train_loss,val_auc,val_f1\n")

    for epoch in range(start_epoch, min(t["epochs"], stop_epoch)):
        sampler.set_epoch(epoch)
        epoch_losses = []
        print(f"epoch {epoch}: degradation levels 1..{sampler.max_level()}")
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(batch["image"])
            out = {k: ([x.float() for x in v] if isinstance(v, list) else v.float()) for k, v in out.items()}
            loss, parts = total_loss(out, batch, cfg, supcon_proj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            opt.step()
            sched.step()
            ema.update(model)
            epoch_losses.append(loss.item())
            if step % 50 == 0:
                print(f"  step {step}/{steps_per_epoch} loss {loss.item():.4f} "
                      + " ".join(f"{k} {v:.3f}" for k, v in parts.items()))

        with ema.applied(model):
            auc, f1 = validate(model, val_loader, device, amp)
            ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch}: held-out AUC {auc:.4f}  partial-edit pixel F1 {f1:.4f}")
        with open(history, "a") as fh:
            fh.write(f"{epoch},{np.mean(epoch_losses):.5f},{auc:.5f},{f1:.5f}\n")
        score = float(np.nanmean([auc, f1]))
        if score > best:
            best = score
            torch.save({"model": ema_state, "config": cfg}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "supcon_proj": supcon_proj.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "ema": ema.shadow,
                    "epoch": epoch, "best": best}, out_dir / "last.pt")
    if min(t["epochs"], stop_epoch) < t["epochs"]:
        print(f"paused after epoch {epoch}; continue with --resume {out_dir / 'last.pt'}")
    else:
        print(f"done; best EMA weights in {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
