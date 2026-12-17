"""Overlays: filled mask with outline, and a confidence heatmap."""

from __future__ import annotations

import cv2
import numpy as np

TEAL = np.array([46, 196, 182], np.float32)
AMBER = np.array([244, 162, 97], np.float32)
WHITE = np.array([255, 255, 255], np.float32)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Greyscale slice -> float RGB in [0, 255], windowed at the 0.5th / 99.5th percentiles."""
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


def mask_overlay(
    image: np.ndarray,
    prob: np.ndarray | None,
    color: np.ndarray = TEAL,
    ground_truth: np.ndarray | None = None,
    size: int = 448,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Liver filled and outlined in `color`; optional ground truth as a dashed white outline.

    By default the mask is ``prob > 0.5``; pass ``mask`` to draw a post-processed mask instead.
    """
    big = _upscale(to_rgb(image), size)
    H, W = big.shape[:2]
    if mask is None:
        if prob is None:
            raise ValueError("give prob or mask")
        m = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    else:
        m = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    out = big.copy()
    out[m] = out[m] * 0.55 + color * 0.45
    out[_outline(m, 3)] = color
    if ground_truth is not None:
        g = cv2.resize(ground_truth.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        yy, xx = np.nonzero(_outline(g, 2))
        keep = ((yy // 6 + xx // 6) % 2) == 0
        out[yy[keep], xx[keep]] = WHITE
    return out.clip(0, 255).astype(np.uint8)


def confidence_overlay(image: np.ndarray, prob: np.ndarray, size: int = 448) -> np.ndarray:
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


def coronal_overlay(
    volume: np.ndarray,
    mask: np.ndarray,
    row: int,
    spacing: tuple[float, float, float],
    axial_index: int | None = None,
    color: np.ndarray = TEAL,
    size: int = 448,
) -> np.ndarray:
    """Coronal reformat of a display-layout volume (z, row, col) at ``row``, superior at the top.

    The height is scaled by the slice spacing so the anatomy keeps its true proportions. A thin
    white line marks the axial slice currently shown, if ``axial_index`` is given.
    """
    sz, _, sx = spacing
    img = np.ascontiguousarray(volume[::-1, row, :], dtype=np.float32)
    m = np.ascontiguousarray(mask[::-1, row, :])
    z, w = img.shape
    h_true = max(1, int(round(z * sz / sx)))
    img_r = np.asarray(cv2.resize(img, (w, h_true), interpolation=cv2.INTER_LINEAR))
    m_r = np.asarray(cv2.resize(m.astype(np.uint8), (w, h_true), interpolation=cv2.INTER_NEAREST))
    out = mask_overlay(img_r, None, color, size=size, mask=m_r)
    if axial_index is not None:
        y = int(round((z - 1 - axial_index + 0.5) / z * out.shape[0]))
        y = min(max(y, 0), out.shape[0] - 1)
        out[y, ::2] = 255
    return out


def uncertainty_overlay(image: np.ndarray, std: np.ndarray, size: int = 448, vmax: float = 0.35) -> np.ndarray:
    """Heatmap of the TTA standard deviation (dark = stable, bright = unstable) blended over the image."""
    big = _upscale(to_rgb(image), size)
    H, W = big.shape[:2]
    s = np.clip(cv2.resize(std.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) / vmax, 0, 1)
    heat = cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1].astype(np.float32)
    a = np.clip(s * 1.5, 0, 0.85)[..., None]
    return (big * (1 - a) + heat * a).clip(0, 255).astype(np.uint8)
