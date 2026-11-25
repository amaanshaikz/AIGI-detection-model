"""Image-only degradations, grouped into Ant International's four difficulty levels.

Every op takes and returns an RGB uint8 array of the same shape, so masks never need changing.
"""
import random

import cv2
import numpy as np


def jpeg(img, s, rng):
    q = int(np.clip(100 - 70 * s + rng.uniform(-5, 5), 30, 100))
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def webp(img, s, rng):
    q = int(np.clip(100 - 70 * s, 30, 100))
    ok, buf = cv2.imencode(".webp", img[..., ::-1], [cv2.IMWRITE_WEBP_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def blur(img, s, rng):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=0.3 + 2.7 * s)


def noise(img, s, rng):
    out = img.astype(np.float32) + rng.normal(0, 1 + 11 * s, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def resample(img, s, rng):
    """Down-scale then back up, with random interpolation: resampling traces, same shape."""
    h, w = img.shape[:2]
    f = 1 - 0.5 * s * rng.uniform(0.5, 1)
    interps = [cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_NEAREST]
    small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=int(rng.choice(interps)))
    return cv2.resize(small, (w, h), interpolation=int(rng.choice(interps)))


def color(img, s, rng):
    out = img.astype(np.float32)
    out = out * (1 + rng.uniform(-0.3, 0.3) * s) + rng.uniform(-25, 25) * s  # contrast, brightness
    gray = out.mean(axis=2, keepdims=True)
    out = gray + (out - gray) * (1 + rng.uniform(-0.4, 0.4) * s)  # saturation
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma(img, s, rng):
    g = 1 + rng.uniform(-0.4, 0.4) * s
    return (255 * (img / 255.0) ** g).astype(np.uint8)


def sharpen(img, s, rng):
    soft = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.addWeighted(img, 1 + s, soft, -s, 0)


def equalize(img, s, rng):
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def overlay_text(img, s, rng):
    """Watermark-like text, as in NTIRE's robust track."""
    out = img.copy()
    h, w = out.shape[:2]
    scale = 0.4 + s * min(h, w) / 300
    org = (int(rng.uniform(0, w * 0.6)), int(rng.uniform(h * 0.2, h)))
    shade = int(rng.uniform(0, 255))
    cv2.putText(out, "SAMPLE", org, cv2.FONT_HERSHEY_SIMPLEX, scale, (shade,) * 3, max(1, int(2 * scale)))
    return cv2.addWeighted(img, 0.5, out, 0.5, 0) if rng.uniform() < 0.5 else out


OPS = [jpeg, webp, blur, noise, resample, color, gamma, sharpen, equalize, overlay_text]

# level: (min ops, max ops, severity range)
LEVELS = {1: (0, 0, (0.0, 0.0)), 2: (1, 3, (0.0, 0.5)), 3: (3, 6, (0.2, 0.8)), 4: (6, 6, (0.6, 1.0))}


def degrade(img: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    lo, hi, (s_lo, s_hi) = LEVELS[level]
    n = int(rng.integers(lo, hi + 1))
    ops = random.Random(int(rng.integers(1 << 31))).sample(OPS, n)
    if level >= 2 and jpeg not in ops and rng.uniform() < 0.5:
        ops.append(jpeg)  # JPEG is the most common real-world op; keep it frequent (ISPL used p=0.7)
    for op in ops:
        img = op(img, float(rng.uniform(s_lo, s_hi)), rng)
    return img
