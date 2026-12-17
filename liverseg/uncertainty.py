"""Test-time augmentation (TTA) for per-pixel uncertainty.

The network never saw flips or rotations, so TTA only uses perturbations that stay inside the training
distribution: a gamma change of the normalised intensities, a small zoom about the image centre, and a
little Gaussian noise. Each variant is predicted in one batch, mapped back to the original geometry, and
the per-pixel mean and variance of the probabilities are returned.

The segmentation mask is *not* changed: it still comes from the single un-augmented pass thresholded at
0.5, so all published Dice numbers stay valid. TTA only adds the uncertainty estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .inference import IMG_SIZE, Model, forward_probs, preprocess

Transform = tuple[float, float, float]  # (gamma, zoom, noise std)

# The first entry must be the identity.
TTA_TRANSFORMS: tuple[Transform, ...] = (
    (1.0, 1.00, 0.00),
    (0.80, 1.00, 0.00),
    (1.25, 1.00, 0.00),
    (1.0, 0.92, 0.00),
    (1.0, 1.08, 0.00),
    (0.80, 1.08, 0.00),
    (1.25, 0.92, 0.00),
    (1.0, 1.00, 0.03),
)
_C = (IMG_SIZE - 1) / 2.0


@dataclass
class TTAResult:
    """Per-pixel outputs at the input image's size."""

    prob: np.ndarray  # single un-augmented pass (the one used for the mask)
    mean: np.ndarray  # mean probability over all TTA variants
    var: np.ndarray  # variance of the probability over the variants

    @property
    def mask(self) -> np.ndarray:
        """Boolean mask from the single pass (probability > 0.5)."""
        return self.prob > 0.5

    @property
    def std(self) -> np.ndarray:
        """Per-pixel standard deviation over the TTA variants."""
        return np.sqrt(self.var)

    def uncertain_fraction(self, std_thr: float = 0.1) -> float:
        """Share of the predicted liver area (or of the uncertain region, if larger) that is unstable.

        A pixel is unstable if its TTA standard deviation exceeds ``std_thr`` or its mean probability is in
        the band (0.2, 0.8). The count is divided by the larger of the mask area and the unstable area, so the
        value is in [0, 1].
        """
        unstable = (self.std > std_thr) | ((self.mean > 0.2) & (self.mean < 0.8))
        denom = max(int(self.mask.sum()), int(unstable.sum()), 1)
        return float(unstable.sum()) / denom


def _augment(x: np.ndarray, gamma: float, zoom: float, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply one variant to a preprocessed slice in [-1, 1]. Returns the input and its affine matrix."""
    u = (x + 1.0) / 2.0
    if gamma != 1.0:
        u = np.power(np.clip(u, 0, 1), gamma)
    m = cv2.getRotationMatrix2D((_C, _C), 0.0, zoom)
    if zoom != 1.0:
        u = cv2.warpAffine(
            u, m, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
    if noise:
        u = np.clip(u + np.random.default_rng(seed).normal(0, noise, u.shape).astype(np.float32), 0, 1)
    return (u * 2.0 - 1.0).astype(np.float32), m


def _unwarp(p: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map a probability map back to the original geometry, plus a validity mask for pixels it covers."""
    if np.allclose(m, cv2.getRotationMatrix2D((_C, _C), 0.0, 1.0)):
        return p, np.ones_like(p)
    flags, border = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, cv2.BORDER_CONSTANT
    back = cv2.warpAffine(p, m, (IMG_SIZE, IMG_SIZE), flags=flags, borderMode=border, borderValue=0.0)
    ones = cv2.warpAffine(np.ones_like(p), m, (IMG_SIZE, IMG_SIZE), flags=flags, borderMode=border, borderValue=0.0)
    valid = np.asarray(ones) > 0.999
    return back, valid.astype(np.float32)


def tta_batch(
    net: Model, images: list[np.ndarray], transforms: Sequence[Transform] = TTA_TRANSFORMS
) -> list[TTAResult]:
    """TTA for several 2D slices at once (one forward pass per slice-chunk)."""
    t = len(transforms)
    xs, ms = [], []
    for i, img in enumerate(images):
        x = preprocess(img)
        for j, (g, z, n) in enumerate(transforms):
            xa, m = _augment(x, g, z, n, seed=1000 * i + j)
            xs.append(xa)
            ms.append(m)
    batch = np.stack(xs)
    probs = np.concatenate([forward_probs(net, batch[s : s + 64]) for s in range(0, len(xs), 64)])

    out = []
    for i, img in enumerate(images):
        ps, ws = zip(*(_unwarp(probs[i * t + j], ms[i * t + j]) for j in range(t)), strict=True)
        ps, ws = np.stack(ps), np.stack(ws)
        wsum = np.maximum(ws.sum(0), 1e-6)
        mean = (ps * ws).sum(0) / wsum
        var = (ws * (ps - mean) ** 2).sum(0) / wsum
        h, w = img.shape[:2]

        def up(a: np.ndarray, h: int = h, w: int = w) -> np.ndarray:
            return cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        out.append(TTAResult(prob=up(ps[0]), mean=np.clip(up(mean), 0, 1), var=np.maximum(up(var), 0)))
    return out


def tta_predict(net: Model, image: np.ndarray, transforms: Sequence[Transform] = TTA_TRANSFORMS) -> TTAResult:
    """TTA for one 2D slice. ``result.prob`` equals ``predict(net, image).prob``."""
    return tta_batch(net, [image], transforms)[0]
