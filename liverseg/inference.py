"""Loading, preprocessing and prediction for the liver MRI segmenter."""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from .model import UNet

IMG_SIZE = 128
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    "ours": ("CT + GIN + real MRI + synthetic MRI", "weights/ours_ctmrisyngin_p30_seed0.pt"),
    "baseline": ("CT + real MRI (no synthesis, no GIN)", "weights/baseline_ctmri_p30_seed0.pt"),
}


def load_model(name: str = "ours", device: str = "cpu") -> UNet:
    """Load one of the bundled models by name ("ours" or "baseline")."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    net = UNet()
    state = torch.load(os.path.join(ROOT, MODELS[name][1]), map_location=device)
    net.load_state_dict(state)
    return net.to(device).eval()


def _is_dicom(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def load_image(path: str) -> np.ndarray:
    """Read PNG / JPG / BMP / TIFF (8- or 16-bit) or DICOM into a float32 2D array."""
    if _is_dicom(path):
        import pydicom

        a = pydicom.dcmread(path).pixel_array.astype(np.float32)
        return a[a.shape[0] // 2] if a.ndim == 3 else a  # multi-frame: middle frame
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I", "F"):
        return np.array(im, dtype=np.float32)
    return np.array(im.convert("L"), dtype=np.float32)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Resize to 128 x 128 (bilinear) and min-max scale to [-1, 1], the same steps used in training."""
    x = cv2.resize(image.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(x.min()), float(x.max())
    return ((x - lo) / (hi - lo + 1e-8) * 2.0 - 1.0).astype(np.float32)


@dataclass
class Prediction:
    prob: np.ndarray  # liver probability at the input's size, float32 in [0, 1]

    @property
    def mask(self) -> np.ndarray:
        return self.prob > 0.5

    @property
    def area_percent(self) -> float:
        return 100.0 * float(self.mask.mean())

    @property
    def mean_confidence(self) -> float:
        m = self.mask
        return float(self.prob[m].mean()) if m.any() else float("nan")

    @property
    def uncertain_percent(self) -> float:
        """Pixels with probability in (0.2, 0.8), as a share of the predicted liver area."""
        band = (self.prob > 0.2) & (self.prob < 0.8)
        return 100.0 * float(band.sum()) / max(1, int(self.mask.sum()))


@torch.no_grad()
def predict(net: UNet, image: np.ndarray) -> Prediction:
    """Segment one 2D slice. Returns the probability map resized back to the input size."""
    x = torch.from_numpy(preprocess(image))[None, None]
    p = torch.sigmoid(net(x.to(next(net.parameters()).device)))[0, 0].cpu().numpy()
    h, w = image.shape[:2]
    return Prediction(cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0
