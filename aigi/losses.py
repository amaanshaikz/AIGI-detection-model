"""Losses (design doc, "Training procedure" -> "Losses"). All pixel losses ignore padded pixels."""
import torch
import torch.nn.functional as F


def focal_bce(logits, target, gamma: float, alpha: float):
    """Binary focal loss (MICV used gamma=2, alpha=0.5)."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.exp(-bce)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t) ** gamma * bce).mean()


def dice_loss(prob, target, valid):
    """Soft Dice per image. Images with an empty target and empty prediction cost ~0."""
    prob, target = prob * valid, target * valid
    inter = (prob * target).sum((1, 2, 3))
    union = prob.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (union + 1)).mean()


def masked_bce(logits, target, weight):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp(min=1)


def supcon(features, labels, temperature: float):
    """Supervised contrastive loss (Khosla et al.) on L2-normalized features."""
    z = F.normalize(features, dim=1)
    sim = z @ z.t() / temperature
    n = z.shape[0]
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has_pos = pos.any(1)
    if not has_pos.any():
        return sim.new_zeros(())
    mean_log_pos = (log_prob * pos).sum(1)[has_pos] / pos.sum(1)[has_pos]
    return -mean_log_pos.mean()


def patch_targets(mask, valid, patch: int = 16):
    """Fraction of fake pixels per 16x16 cell (soft target), and which cells hold any valid pixel."""
    v = F.avg_pool2d(valid, patch)
    t = F.avg_pool2d(mask * valid, patch) / v.clamp(min=1e-6)
    return t, (v > 0).float()


def total_loss(out: dict, batch: dict, cfg: dict, supcon_proj) -> tuple[torch.Tensor, dict]:
    c = cfg["loss"]
    label, mask, valid, edge = batch["label"], batch["mask"], batch["valid"], batch["edge"]

    det = focal_bce(out["det_logit"], label, c["focal_gamma"], c["focal_alpha"])

    pt, pv = patch_targets(mask, valid)
    patch = masked_bce(out["coarse"], pt, pv) + dice_loss(torch.sigmoid(out["coarse"]), pt, pv)

    pixel_w = valid * (1 + c["edge_boost"] * edge)
    mask_l = masked_bce(out["mask_logits"], mask, pixel_w) + dice_loss(out["mask"], mask, valid)

    sc = supcon(supcon_proj(out["mac_feat"]), label.long(), c["supcon_temp"])

    loss = det + c["patch_weight"] * patch + c["mask_weight"] * mask_l + c["supcon_weight"] * sc
    parts = {"det": det, "patch": patch, "mask": mask_l, "supcon": sc}
    return loss, {k: float(v.detach()) for k, v in parts.items()}
