"""Convert published Noiseprint weights into this repo's noise-print CNN (an alternative to pretrain_noiseprint.py).

    python scripts/convert_noiseprint.py --src noiseprint-pytorch/pretrained_weights/model_qf101.pth \
        --out runs/noiseprint.pt

Then set  model.noiseprint_ckpt: runs/noiseprint.pt  in your config. The real model keeps forensic_width 64 and
forensic_depth 17, which the converted network needs.

LICENSE: Noiseprint (Cozzolino and Verdoliva, GRIP-UNINA, University Federico II of Naples) and its PyTorch port
(github.com/RonyAbecidan/noiseprint-pytorch) are free for informational and NON-PROFIT use only; industrial or
profit-oriented use is prohibited; notices must be kept; results made public must cite the authors. This repo does
NOT include the weights: download them yourself, accept that license, and run this converter. If that license does
not suit you, train your own with scripts/pretrain_noiseprint.py.

What the conversion has to undo (the converter checks each run that the result matches the original network):
  * Noiseprint reads a GRAY image (0.299 R + 0.587 G + 0.114 B, divided by 256). Ours reads RGB in [0, 1].
    The first convolution is linear, so folding the gray weights into three channels is exact.
  * Noiseprint keeps batch-norm as gamma / moving mean / moving variance with a separate bias layer. Ours is a
    standard BatchNorm2d (weight, bias, running mean, running var); the separate bias becomes the BatchNorm bias.
  * One weight file per JPEG quality factor (qf51 ... qf100) plus qf101 for uncompressed images. Pick the one closest
    to your images; for mixed web data a high quality such as qf95-qf101 is a reasonable guess (this is a judgment,
    not a tested recommendation).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aigi.forensic import DnCNN  # noqa: E402

LUMA = (0.299, 0.587, 0.114)
SCALE = 255.0 / 256.0  # Noiseprint divides 0-255 values by 256; we divide by 255
EPS = 1e-5


def source_depth(sd):
    idx = {int(k.split(".")[1]) for k in sd if k.startswith("conv_layers.")}
    if not idx or idx != set(range(max(idx) + 1)):
        raise SystemExit("this does not look like a Noiseprint (PyTorch port) state dict: expected keys conv_layers.<i>.*")
    return max(idx) + 1


def convert(sd):
    """Noiseprint (PyTorch port) state dict -> state dict of DnCNN(out_channels=1, width=64, depth=D)."""
    depth = source_depth(sd)
    width = sd["conv_layers.0.0.weight"].shape[0]
    if sd["conv_layers.0.0.weight"].shape[1] != 1 or sd[f"conv_layers.{depth - 1}.0.weight"].shape[0] != 1:
        raise SystemExit("expected a 1-channel input and a 1-channel output (gray Noiseprint)")
    target = DnCNN(out_channels=1, width=width, depth=depth)
    new, conv_i = {}, 0
    for n, m in target.net.named_children():
        n = int(n)
        if isinstance(m, nn.Conv2d):
            w = sd[f"conv_layers.{conv_i}.0.weight"].float()
            if conv_i == 0:  # gray weights -> RGB weights (exact, the layer is linear)
                w = torch.cat([w * (c * SCALE) for c in LUMA], dim=1)
            new[f"net.{n}.weight"] = w
            if m.bias is not None:
                new[f"net.{n}.bias"] = sd[f"conv_layers.{conv_i}.0.bias"].float()
            conv_i += 1
        elif isinstance(m, nn.BatchNorm2d):
            i = conv_i - 1  # the BatchNorm follows the conv it normalizes
            new[f"net.{n}.weight"] = sd[f"conv_layers.{i}.1.gamma"].float()
            new[f"net.{n}.bias"] = sd[f"conv_layers.{i}.2.bias"].float()  # their separate AddBias layer
            new[f"net.{n}.running_mean"] = sd[f"conv_layers.{i}.1.moving_mean"].float()
            new[f"net.{n}.running_var"] = sd[f"conv_layers.{i}.1.moving_variance"].float()
            new[f"net.{n}.num_batches_tracked"] = torch.tensor(0)
    return target, new, depth, width


@torch.no_grad()
def reference_forward(sd, depth, rgb):
    """Noiseprint's own computation, written from its definition, on the gray image it expects."""
    r, g, b = (rgb[:, c:c + 1] * 255.0 for c in range(3))
    x = (LUMA[0] * r + LUMA[1] * g + LUMA[2] * b) / 256.0
    for i in range(depth):
        x = F.conv2d(x, sd[f"conv_layers.{i}.0.weight"].float(), sd.get(f"conv_layers.{i}.0.bias"), padding=1)
        if 0 < i < depth - 1:
            mean, var = sd[f"conv_layers.{i}.1.moving_mean"].view(1, -1, 1, 1), sd[f"conv_layers.{i}.1.moving_variance"].view(1, -1, 1, 1)
            x = sd[f"conv_layers.{i}.1.gamma"].view(1, -1, 1, 1) * (x - mean) / torch.sqrt(var + EPS)
            x = x + sd[f"conv_layers.{i}.2.bias"].view(1, -1, 1, 1)
        if i < depth - 1:
            x = F.relu(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="a model_qf*.pth file from the Noiseprint PyTorch port")
    ap.add_argument("--out", default="runs/noiseprint.pt")
    ap.add_argument("--tolerance", type=float, default=1e-3, help="largest allowed difference to the original network")
    a = ap.parse_args()
    sd = torch.load(a.src, map_location="cpu", weights_only=True)
    target, new, depth, width = convert(sd)
    target.load_state_dict(new)  # strict: a missing or extra key stops here
    target.eval()
    x = torch.rand(1, 3, 96, 96)
    with torch.no_grad():
        ours = target(x)
        theirs = reference_forward(sd, depth, x)
    err = (ours - theirs).abs().max().item()
    scale = theirs.abs().max().item()
    print(f"{depth} layers, width {width}; max difference to the original network {err:.2e} (output scale {scale:.2e})")
    if err > a.tolerance * max(1.0, scale):
        raise SystemExit("the converted network does not match the original: not saved")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, a.out)
    print(f"saved {a.out}; set model.noiseprint_ckpt to it (forensic_width={width}, forensic_depth={depth})")
    print("Reminder: Noiseprint's license allows non-profit and informational use only; cite the authors.")


if __name__ == "__main__":
    main()
