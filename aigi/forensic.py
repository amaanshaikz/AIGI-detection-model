"""Forensic extractors. All run at full resolution on raw [0, 1] pixels and are frozen
during the main training (they are trained once by scripts/pretrain_*.py).

- DnCNN: used twice, as the generator fingerprint (DiffusionPrint-style, 64 channels out)
  and as the camera-noise print (Noiseprint++-style, 1 channel out).
- EdgePrior: EDGER-style seam detector built on fixed high-pass / SRM / Sobel / Laplacian filters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DnCNN(nn.Module):
    """17-layer DnCNN (conv-ReLU, 15x conv-BN-ReLU, conv). Keeps the input's spatial size."""

    def __init__(self, out_channels: int = 64, width: int = 64, depth: int = 17):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(width, out_channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _fixed_filters() -> torch.Tensor:
    """3 SRM-like residual filters + Sobel x, Sobel y + Laplacian, each 5x5."""
    srm1 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
                         [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], dtype=torch.float32) / 4
    srm2 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                         [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12
    srm3 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0],
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32) / 2
    sobel_x = torch.zeros(5, 5)
    sobel_x[1:4, 1:4] = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    sobel_y = sobel_x.t().clone()
    lap = torch.zeros(5, 5)
    lap[1:4, 1:4] = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
    return torch.stack([srm1, srm2, srm3, sobel_x, sobel_y, lap]).unsqueeze(1)  # (6,1,5,5)


class _DilatedBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return F.relu(x + self.conv(x))


class EdgePrior(nn.Module):
    """Predicts a soft map of edit boundaries from semantics-free residuals (EDGER, Sec. 3.1).

    Input: RGB in [0, 1]. Output: edge logits, 1 x H x W.
    Fixed features (11 ch): high-pass (RGB - blur, 3), 3 SRM residuals, Sobel x, y, Laplacian,
    |Sobel|, and high-pass energy.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        self.register_buffer("filters", _fixed_filters(), persistent=False)
        g = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32)
        g = (g[:, None] * g[None, :]) / 256
        self.register_buffer("blur", g.expand(3, 1, 5, 5).clone(), persistent=False)
        self.stem = nn.Sequential(nn.Conv2d(11, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(*[_DilatedBlock(width, d) for d in (1, 2, 4, 8)])
        self.global_fc = nn.Linear(width, width)
        self.out = nn.Conv2d(width, 1, 1)

    def residuals(self, x):
        high_pass = x - F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), self.blur, groups=3)
        luma = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        r = F.conv2d(F.pad(luma, (2, 2, 2, 2), mode="reflect"), self.filters)  # 6 ch
        sobel_mag = torch.sqrt(r[:, 3:4] ** 2 + r[:, 4:5] ** 2 + 1e-8)
        hp_energy = high_pass.abs().mean(1, keepdim=True)
        return torch.cat([high_pass, r, sobel_mag, hp_energy], dim=1)  # 3 + 6 + 1 + 1 = 11 ch

    def forward(self, x):
        h = self.blocks(self.stem(self.residuals(x)))
        h = h + self.global_fc(h.mean((2, 3)))[:, :, None, None]  # image-level context
        return self.out(h)
