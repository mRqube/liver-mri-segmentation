"""Per-slice quality flags: is the input plausible, and should the prediction be trusted?

Two kinds of checks, both deliberately simple and explainable:

* **Input checks** (level ``"error"``) use image statistics only: colour photos, blank or binary images,
  and intensity layouts unlike an abdominal MRI slice (no dark background, mostly bright pixels as in an
  inverted image, no structure). Thresholds were set on training-distribution MRI and give no false alarms on
  the 1,863 AMOS test slices. They do **not** detect a CT or a T1 slice: those have MRI-like statistics.
* **Prediction checks** (level ``"warning"``): no liver found, or high TTA uncertainty. A left-right flip is
  checked per volume (see ``liverseg.volume.orientation_check``): on single slices a mirror test was too
  unreliable (2-5 % false alarms for 20-30 % detection on training-distribution MRI), but flipped slices
  usually trigger the uncertainty flag.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .inference import preprocess
from .uncertainty import TTAResult

UNCERTAIN_FRACTION_THR = 0.75  # 90th percentile on training-distribution MRI (scripts/fit_uncertainty_threshold.py)
COLOURFUL_THR = 15.0  # Hasler-Susstrunk colourfulness of an RGB upload


@dataclass(frozen=True)
class Flag:
    """A quality warning or input error for one slice."""

    code: str
    level: str  # "error" (input out of range) or "warning" (prediction may be unreliable)
    message: str

    def as_dict(self) -> dict:
        """Plain dict, for JSON responses."""
        return {"code": self.code, "level": self.level, "message": self.message}


def colourfulness(rgb: np.ndarray) -> float:
    """Hasler & Susstrunk (2003) colourfulness; about 0 for greyscale, above ~15 for colour photos."""
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def image_stats(image: np.ndarray) -> dict[str, float]:
    """Statistics of the slice after the model's own preprocessing (128 x 128, scaled to [0, 1])."""
    u = (preprocess(image) + 1.0) / 2.0
    gx = cv2.Sobel(u, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(u, cv2.CV_32F, 0, 1)
    return {
        "dark_fraction": float((u < 0.1).mean()),
        "bright_fraction": float((u > 0.9).mean()),
        "mean": float(u.mean()),
        "median": float(np.median(u)),
        "std": float(u.std()),
        "gradient": float(np.sqrt(gx**2 + gy**2).mean()),
    }


def check_input(image: np.ndarray, rgb: np.ndarray | None = None) -> list[Flag]:
    """Flags for an input slice. ``rgb`` is the original upload if it had colour channels."""
    flags: list[Flag] = []

    def err(code: str, msg: str) -> None:
        flags.append(Flag(code, "error", msg))

    if rgb is not None and rgb.ndim == 3 and rgb.shape[2] >= 3 and colourfulness(rgb[..., :3]) > COLOURFUL_THR:
        err("colour_image", "This looks like a colour photo or screenshot, not a greyscale MRI slice.")
    if image.ndim != 2 or min(image.shape) < 32:
        err("too_small", "The image must be a single 2D slice of at least 32 x 32 pixels.")
        return flags
    if float(image.max()) == float(image.min()):
        err("blank", "The image is blank (all pixels have the same value).")
        return flags
    if len(np.unique(image)) <= 8:
        err("few_values", "The image has very few grey levels; it looks like a mask or a drawing, not a scan.")
        return flags

    s = image_stats(image)
    if s["dark_fraction"] < 0.10:
        err("no_background", "Almost no dark background around the body; this does not look like an MRI slice.")
    elif s["dark_fraction"] > 0.92:
        err("mostly_empty", "The image is almost entirely dark; there is little or no anatomy to segment.")
    if s["mean"] > 0.50 or s["median"] > 0.60 or s["bright_fraction"] > 0.20:
        err("too_bright", "Most pixels are bright; the contrast may be inverted or this is not an MRI slice.")
    if s["gradient"] < 0.07 or s["std"] < 0.06:
        err("no_structure", "The image has almost no structure or contrast.")
    elif s["gradient"] > 0.75:
        err("noisy", "The image is dominated by noise or fine texture.")
    return flags


def check_prediction(tta: TTAResult) -> list[Flag]:
    """Flags about the model's output for one slice."""
    flags: list[Flag] = []
    mask = tta.mask
    if not mask.any():
        flags.append(Flag("empty_mask", "warning", "No liver found. Check that this is an axial slice at liver level."))
        return flags
    u = tta.uncertain_fraction()
    if u > UNCERTAIN_FRACTION_THR:
        flags.append(
            Flag(
                "high_uncertainty",
                "warning",
                f"High uncertainty: {100 * u:.0f}% of the liver region changes under small "
                "intensity and scale perturbations. Treat this mask with caution.",
            )
        )
    return flags


def assess(image: np.ndarray, tta: TTAResult, rgb: np.ndarray | None = None) -> list[Flag]:
    """All flags for one slice, input checks first."""
    return check_input(image, rgb) + check_prediction(tta)
