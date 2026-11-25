"""Whole-image inference at native resolution (design doc, "Inference, thresholds and deployment").

Images are never downscaled: they are padded to a multiple of 16 and, if larger than one tile,
cut into overlapping tiles whose masks are blended with a Hann window (EDGER).
"""
import numpy as np
import torch

from .model import topk_mean


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    return starts + [length - tile]


def _hann(h: int, w: int) -> np.ndarray:
    win = np.outer(np.hanning(h + 2)[1:-1], np.hanning(w + 2)[1:-1])
    return np.maximum(win, 1e-3).astype(np.float32)  # never zero, so image borders still count


@torch.inference_mode()
def predict(model, img: np.ndarray, cfg: dict, device) -> dict:
    """img: RGB uint8 (H, W, 3). Returns raw scores, the soft mask and type probabilities."""
    c = cfg["infer"]
    tile = c["tile"] // 16 * 16
    stride = tile - c["overlap"]
    h, w = img.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16
    padded = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else img
    H, W = padded.shape[:2]
    x_full = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).float().div(255)[None]

    acc = np.zeros((H, W), np.float32)
    weight = np.zeros((H, W), np.float32)
    p_global = 0.0
    use_amp = device.type == "cuda" and cfg["train"].get("amp", False)
    for y in _starts(H, tile, stride):
        for x in _starts(W, tile, stride):
            th, tw = min(tile, H), min(tile, W)
            crop = x_full[:, :, y:y + th, x:x + tw].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(crop)
            m = out["mask"][0, 0].float().cpu().numpy()
            win = _hann(th, tw)
            acc[y:y + th, x:x + tw] += m * win
            weight[y:y + th, x:x + tw] += win
            p_global = max(p_global, float(out["p_global"][0]))

    mask = (acc / weight)[:h, :w]
    q = float(topk_mean(torch.from_numpy(mask)[None, None], model.topk_frac)[0])
    return {"score": max(p_global, q), "p_global": p_global, "mask": mask}


def decide(pred: dict, thresholds: dict) -> dict:
    """Apply the two thresholds. A real verdict always comes with an empty mask."""
    if pred["score"] < thresholds["det"]:
        return {"fake": False, "score": pred["score"], "mask": np.zeros(pred["mask"].shape, np.uint8)}
    return {"fake": True, "score": pred["score"], "mask": (pred["mask"] >= thresholds["mask"]).astype(np.uint8)}


def load_model(ckpt_path: str, device) -> tuple:
    """Rebuild the model from a best.pt written by scripts/train.py. Returns (model, cfg)."""
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ck["config"]
    for key in ("fingerprint_ckpt", "noiseprint_ckpt", "edge_prior_ckpt"):
        cfg["model"][key] = None  # their weights are already inside the checkpoint
    from .model import AIGIModel
    model = AIGIModel(cfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg
