"""Stage 1b: train the edge prior on soft multi-scale edit boundaries (EDGER), then freeze it.

Use a manifest of spliced edits (type edited/trad, with masks) plus some real images.

    python scripts/pretrain_edge.py --config configs/default.yaml --manifest data/edge_train.csv
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.config import load_config  # noqa: E402
from aigi.data import CropBatchSampler, ForensicDataset  # noqa: E402
from aigi.forensic import EdgePrior  # noqa: E402
from aigi.losses import dice_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="runs/edge_prior.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = ForensicDataset(args.manifest, cfg, train=True)
    sampler = CropBatchSampler(len(data), args.batch_size, cfg["data"]["crop_sizes"], [[0, 2]])
    loader = DataLoader(data, batch_sampler=sampler, num_workers=cfg["data"]["num_workers"])
    model = EdgePrior().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for step, batch in enumerate(loader):
            x, target, valid = (batch[k].to(device) for k in ("image", "edge", "valid"))
            logits = model(x)
            bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum()
            loss = bce + dice_loss(torch.sigmoid(logits), target, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}; set model.edge_prior_ckpt to it")


if __name__ == "__main__":
    main()
