"""Overlays: filled mask with outline, and a confidence heatmap."""
from __future__ import annotations

import cv2
import numpy as np

TEAL = np.array([46, 196, 182], np.float32)
AMBER = np.array([244, 162, 97], np.float32)
WHITE = np.array([255, 255, 255], np.float32)


def to_rgb(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
    g = np.clip((image - lo) / (hi - lo + 1e-8), 0, 1) * 255
    return np.repeat(g[..., None], 3, 2).astype(np.float32)


def _upscale(img: np.ndarray, target: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = target / max(h, w)
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=interp)


def _outline(mask: np.ndarray, thick: int = 2) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((thick, thick), np.uint8)) > 0


def mask_overlay(image, prob, color=TEAL, ground_truth=None, size: int = 448) -> np.ndarray:
    """Liver filled and outlined in `color`; optional ground truth as a dashed white outline."""
    big = _upscale(to_rgb(image), size)
    H, W = big.shape[:2]
    m = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    out = big.copy()
    out[m] = out[m] * 0.55 + color * 0.45
    out[_outline(m, 3)] = color
    if ground_truth is not None:
        g = cv2.resize(ground_truth.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        yy, xx = np.nonzero(_outline(g, 2))
        keep = ((yy // 6 + xx // 6) % 2) == 0
        out[yy[keep], xx[keep]] = WHITE
    return out.clip(0, 255).astype(np.uint8)


def confidence_overlay(image, prob, size: int = 448) -> np.ndarray:
    """Inferno heatmap of the liver probability; light-blue edge marks the uncertain band (0.2-0.8)."""
    big = _upscale(to_rgb(image), size)
    H, W = big.shape[:2]
    p = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((p * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32)
    a = np.clip(p * 1.6, 0, 0.85)[..., None]
    out = big * (1 - a) + heat * a
    band = (p > 0.2) & (p < 0.8)
    out[_outline(band, 2) & band] = np.array([120, 200, 255], np.float32)
    return out.clip(0, 255).astype(np.uint8)
