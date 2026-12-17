"""Loading, preprocessing and prediction for the liver MRI segmenter."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:  # torch is only needed for the PyTorch backend; the ONNX service runs without it
    from .model import UNet

Model = Any  # a torch UNet or an OnnxModel: anything forward_probs() accepts

IMG_SIZE = 128
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    "ours": ("CT + GIN + real MRI + synthetic MRI", "weights/ours_ctmrisyngin_p30_seed0.pt"),
    "baseline": ("CT + real MRI (no synthesis, no GIN)", "weights/baseline_ctmri_p30_seed0.pt"),
}


def load_model(name: str = "ours", device: str = "cpu") -> UNet:
    """Load one of the bundled PyTorch models by name ("ours" or "baseline").

    For the onnxruntime backend use :func:`liverseg.onnx_backend.load_onnx_model`.
    """
    import torch

    from .model import UNet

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
    with open(path, "rb") as f:
        return load_image_bytes(f.read())


def load_image_bytes(data: bytes) -> np.ndarray:
    """Like :func:`load_image`, from bytes in memory (nothing is written to disk)."""
    if len(data) > 132 and data[128:132] == b"DICM":
        import pydicom

        a = pydicom.dcmread(io.BytesIO(data)).pixel_array.astype(np.float32)
        return a[a.shape[0] // 2] if a.ndim == 3 else a  # multi-frame: middle frame
    im = Image.open(io.BytesIO(data))
    if im.mode in ("I;16", "I;16B", "I", "F"):
        return np.array(im, dtype=np.float32)
    return np.array(im.convert("L"), dtype=np.float32)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Resize to 128 x 128 (bilinear) and min-max scale to [-1, 1], the same steps used in training."""
    x = cv2.resize(image.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(np.min(x)), float(np.max(x))
    return ((x - lo) / (hi - lo + 1e-8) * 2.0 - 1.0).astype(np.float32)


@dataclass
class Prediction:
    """Liver probability for one slice, with summary properties."""

    prob: np.ndarray  # liver probability at the input's size, float32 in [0, 1]

    @property
    def mask(self) -> np.ndarray:
        """Boolean liver mask (probability > 0.5)."""
        return self.prob > 0.5

    @property
    def area_percent(self) -> float:
        """Share of the slice predicted as liver, in percent."""
        return 100.0 * float(self.mask.mean())

    @property
    def mean_confidence(self) -> float:
        """Mean probability inside the mask (NaN if the mask is empty)."""
        m = self.mask
        return float(self.prob[m].mean()) if m.any() else float("nan")

    @property
    def uncertain_percent(self) -> float:
        """Pixels with probability in (0.2, 0.8), as a share of the predicted liver area."""
        band = (self.prob > 0.2) & (self.prob < 0.8)
        return 100.0 * float(band.sum()) / max(1, int(self.mask.sum()))


def forward_probs(net: Model, x: np.ndarray) -> np.ndarray:
    """Liver probabilities for a batch of preprocessed slices ``x`` (N, 128, 128) -> (N, 128, 128).

    Works with a PyTorch UNet or an :class:`~liverseg.onnx_backend.OnnxModel`; every prediction path in the
    package goes through here, so both backends share preprocessing and post-processing exactly.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    if hasattr(net, "probs"):  # OnnxModel
        return net.probs(x)
    import torch

    with torch.no_grad():
        device = next(net.parameters()).device
        return torch.sigmoid(net(torch.from_numpy(x)[:, None].to(device)))[:, 0].cpu().numpy()


def predict(net: Model, image: np.ndarray) -> Prediction:
    """Segment one 2D slice. Returns the probability map resized back to the input size."""
    p = forward_probs(net, preprocess(image)[None])[0]
    h, w = image.shape[:2]
    return Prediction(cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice overlap of two binary masks (1.0 if both are empty)."""
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0
