"""The full model. See the design doc, section "Components and why each was chosen".

Input: RGB in [0, 1], shape (B, 3, H, W), with H and W multiples of 16.
Output dict:
    p_global    (B,)            MAC head probability that the image is fake
    det_logit   (B,)            the same, as a logit (for the loss)
    mac_feat    (B, 6*D)        MAC feature (for the supervised contrastive loss)
    coarse      (B,1,H/16,W/16) coarse heatmap logits
    mask_logits (B,1,H,W)       refined mask logits
    mask        (B,1,H,W)       refined mask probabilities
    score       (B,)            final fake score = max(p_global, top-k mean of mask)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from .forensic import DnCNN, EdgePrior

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Backbone(nn.Module):
    """DINOv3 ViT with LoRA on the attention projections. Returns the last layer's tokens.

    `full_finetune=True` skips LoRA and trains every backbone weight instead. Use this ONLY for a
    random, untrained backbone (tiny=True): LoRA's whole point is to protect a PRETRAINED backbone's
    knowledge, and freezing a backbone that has no knowledge yet (random init) just blocks learning,
    including in the patch embedding that turns pixels into tokens. Real runs (tiny=False) must use
    LoRA on the pretrained DINOv3 weights, per the design doc.
    """

    def __init__(self, name: str, lora_r: int, lora_alpha: int, drop_path: float, tiny: bool = False,
                 full_finetune: bool = False):
        super().__init__()
        if tiny:  # random small ViT for tests and demos; never for real training
            vit = DINOv3ViTModel(DINOv3ViTConfig(
                hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
                num_register_tokens=4, drop_path_rate=drop_path))
        else:
            if full_finetune:
                raise ValueError("full_finetune is only for tiny=True (a random backbone); "
                                  "a real pretrained DINOv3 must use LoRA")
            vit = DINOv3ViTModel.from_pretrained(name, drop_path_rate=drop_path)
        self.dim = vit.config.hidden_size
        self.num_reg = vit.config.num_register_tokens
        if full_finetune:
            self.vit = vit  # every weight trains; nothing pretrained to protect
        else:
            lora = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
            self.vit = get_peft_model(vit, lora)  # freezes everything except LoRA weights
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        h, w = x.shape[2] // 16, x.shape[3] // 16
        tokens = self.vit(pixel_values=(x - self.mean) / self.std).last_hidden_state
        cls, reg = tokens[:, 0], tokens[:, 1:1 + self.num_reg]
        patch = tokens[:, 1 + self.num_reg:].transpose(1, 2).reshape(tokens.shape[0], self.dim, h, w)
        return cls, reg, patch


class MACHead(nn.Module):
    """Multi-Aspect Classification (DINO-MAC): [CLS ; 4 REG ; mean patch] -> MLP -> logit."""

    def __init__(self, dim: int, num_reg: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim * (2 + num_reg), hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    @staticmethod
    def features(cls, reg, patch):
        return torch.cat([cls, reg.flatten(1), patch.mean((2, 3))], dim=1)

    def forward(self, feat):
        return self.mlp(feat).squeeze(1)


class ForensicFusion(nn.Module):
    """Stride-16 conv stem on (fingerprint + noise print), then a per-token gate:
    fused = backbone_token + gate * projected_forensic_token."""

    def __init__(self, in_ch: int, dim: int):
        super().__init__()
        chs = [in_ch, 96, 192, 384, dim]
        layers = []
        for a, b in zip(chs[:-1], chs[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.GELU()]
        self.stem = nn.Sequential(*layers)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.gate = nn.Conv2d(2 * dim, dim, 1)

    def forward(self, patch, forensic):
        f = self.proj(self.stem(forensic))
        g = torch.sigmoid(self.gate(torch.cat([patch, f], dim=1)))
        return patch + g * f


class RefineHead(nn.Module):
    """Residual boundary refinement at 1/2 resolution, from 1/4-resolution inputs.
    refined = upsample(coarse) + delta."""

    def __init__(self, fp_ch: int, width: int = 64):
        super().__init__()
        self.rgb = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU())
        in_ch = 1 + 1 + fp_ch + 32  # coarse, edge prior, fingerprint, rgb
        blocks = []
        for i in range(4):
            blocks += [nn.Conv2d(in_ch if i == 0 else width, width, 3, padding=1),
                       nn.GroupNorm(8, width), nn.GELU()]
        self.blocks = nn.Sequential(*blocks)
        self.out = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.out.weight)  # starts as a no-op on top of the coarse map
        nn.init.zeros_(self.out.bias)

    def forward(self, x, coarse, edge_logits, fingerprint):
        size4 = (x.shape[2] // 4, x.shape[3] // 4)
        size2 = (x.shape[2] // 2, x.shape[3] // 2)
        inp = torch.cat([
            F.interpolate(coarse, size=size4, mode="bilinear", align_corners=False),
            F.adaptive_avg_pool2d(torch.sigmoid(edge_logits), size4),
            F.adaptive_avg_pool2d(fingerprint, size4),
            self.rgb(x)], dim=1)
        delta = F.interpolate(self.out(self.blocks(inp)), size=size2, mode="bilinear", align_corners=False)
        return F.interpolate(coarse, size=size2, mode="bilinear", align_corners=False) + delta


def topk_mean(prob: torch.Tensor, frac: float) -> torch.Tensor:
    flat = prob.flatten(1)
    k = max(1, int(flat.shape[1] * frac))
    return flat.topk(k, dim=1).values.mean(1)


class AIGIModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.topk_frac = m["score_topk_frac"]
        self.backbone = Backbone(m["backbone"], m["lora_r"], m["lora_alpha"], m["drop_path"], m.get("tiny", False),
                         m.get("full_finetune", False))
        dim, reg = self.backbone.dim, self.backbone.num_reg

        # Frozen forensic stream (weights come from scripts/pretrain_*.py or released checkpoints).
        width, depth = m.get("forensic_width", 64), m.get("forensic_depth", 17)  # smaller only for demos
        self.fingerprint = DnCNN(out_channels=m["fingerprint_ch"], width=width, depth=depth)
        # model.use_noiseprint: false drops the camera noise-print branch entirely (no untrained network in the path).
        self.use_noiseprint = m.get("use_noiseprint", True)
        self.noiseprint = DnCNN(out_channels=1, width=width, depth=depth) if self.use_noiseprint else None
        self.edge_prior = EdgePrior()
        for name, path in (("fingerprint", m.get("fingerprint_ckpt")), ("noiseprint", m.get("noiseprint_ckpt")),
                           ("edge_prior", m.get("edge_prior_ckpt"))):
            if path and getattr(self, name) is not None:
                getattr(self, name).load_state_dict(torch.load(path, map_location="cpu"))
        for module in self.frozen_modules():
            module.requires_grad_(False)

        self.fusion = ForensicFusion(m["fingerprint_ch"] + int(self.use_noiseprint), dim)
        self.mac_head = MACHead(dim, reg)
        self.coarse_head = nn.Sequential(nn.Conv2d(dim, 256, 3, padding=1), nn.GELU(), nn.Conv2d(256, 1, 1))
        self.refine_head = RefineHead(m["fingerprint_ch"])

    def frozen_modules(self):
        return [mod for mod in (self.fingerprint, self.noiseprint, self.edge_prior) if mod is not None]

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.frozen_modules():
            module.eval()  # frozen extractors keep BatchNorm statistics fixed
        return self

    def forward(self, x):
        cls, reg, patch = self.backbone(x)
        with torch.no_grad():
            fp = self.fingerprint(x)
            forensic = torch.cat([fp, self.noiseprint(x)], dim=1) if self.use_noiseprint else fp
            edge = self.edge_prior(x)
        fused = self.fusion(patch, forensic)

        # Detection: the MAC head reads [CLS ; registers ; mean of the fused patch tokens].
        mac_feat = MACHead.features(cls, reg, fused)
        det_logit = self.mac_head(mac_feat)
        p_global = torch.sigmoid(det_logit)

        # Localization: coarse heatmap on the token grid, then residual refinement.
        coarse = self.coarse_head(fused)
        refined = self.refine_head(x, coarse, edge, fp)
        mask_logits = F.interpolate(refined, size=x.shape[2:], mode="bilinear", align_corners=False)
        mask = torch.sigmoid(mask_logits)

        score = torch.maximum(p_global, topk_mean(mask, self.topk_frac))
        return {"p_global": p_global, "det_logit": det_logit, "mac_feat": mac_feat, "coarse": coarse,
                "mask_logits": mask_logits, "mask": mask, "score": score}
