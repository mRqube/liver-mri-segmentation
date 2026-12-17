"""Two interchangeable ways for the Gradio UI to get predictions.

* :class:`LocalBackend` runs the models in-process (the single-container Hugging Face Space).
* :class:`ApiBackend` calls the FastAPI service over HTTP (docker-compose), so the UI container needs neither
  PyTorch nor onnxruntime.

Both return the same small result objects, in the radiological display layout used by the UI.
"""

from __future__ import annotations

import base64
import gzip
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import nibabel as nib
import numpy as np

from .quality import Flag
from .volume import Volume, to_display

if TYPE_CHECKING:
    import httpx


@dataclass
class SliceOut:
    """Prediction for one 2D slice, as the UI needs it."""

    prob: np.ndarray  # float32 liver probability at the input size
    mask: np.ndarray  # bool, prob > 0.5 (exact, also through the API)
    std: np.ndarray | None  # TTA standard deviation, if uncertainty was requested
    uncertain_fraction: float | None
    flags: list[Flag] = field(default_factory=list)


@dataclass
class VolumeOut:
    """Prediction for a volume, in display layout (z, row, col)."""

    mask: np.ndarray  # bool (Z, H, W), display layout
    var: np.ndarray | None  # float32 (Z, H, W) TTA variance, if requested
    volume_ml: float
    slices_with_liver: list[int]
    slice_flags: dict[int, list[Flag]]
    mirror_ratio: float
    possibly_flipped: bool

    @property
    def n_slices(self) -> int:
        """Number of axial slices."""
        return int(self.mask.shape[0])


class LocalBackend:
    """Runs both PyTorch models in this process."""

    name = "in-process"

    def __init__(self) -> None:
        import os

        import torch

        from .inference import load_model

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.nets = {m: load_model(m) for m in ("ours", "baseline")}

    def segment_slice(
        self, image: np.ndarray, data: bytes, rgb: np.ndarray | None, model: str, uncertainty: bool
    ) -> SliceOut:
        """Segment one slice; ``data`` (the raw upload) is unused here."""
        from .inference import predict
        from .quality import assess, check_input
        from .uncertainty import tta_predict

        if uncertainty:
            t = tta_predict(self.nets[model], image)
            return SliceOut(t.prob, t.mask, t.std, t.uncertain_fraction(), assess(image, t, rgb))
        p = predict(self.nets[model], image)
        return SliceOut(p.prob, p.mask, None, None, check_input(image, rgb))

    def segment_volume(self, vol: Volume, data: bytes, model: str, clean: bool, uncertainty: bool) -> VolumeOut:
        """Segment a loaded volume; ``data`` (the raw upload) is unused here."""
        from .volume import segment_volume

        r = segment_volume(self.nets[model], vol, clean=clean, uncertainty=uncertainty)
        return VolumeOut(
            r.mask, r.var, r.volume_ml, r.slices_with_liver, r.slice_flags, r.mirror_ratio, r.possibly_flipped
        )


def _png(b64: str) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise RuntimeError("API returned an unreadable PNG")
    return a


def _nifti(b64: str) -> nib.Nifti1Image:
    return nib.Nifti1Image.from_bytes(gzip.decompress(base64.b64decode(b64)))


class ApiBackend:
    """Client for the FastAPI service. ``client`` can be any httpx-compatible client (e.g. a TestClient)."""

    name = "API"

    def __init__(self, base_url: str, client: httpx.Client | None = None, timeout: float = 600.0) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)

    def _post(self, path: str, data: bytes, filename: str, params: dict) -> dict:
        r = self.client.post(
            f"{self.base_url}{path}",
            files={"file": (filename, data)},
            params={k: str(v).lower() if isinstance(v, bool) else v for k, v in params.items()},
        )
        if r.status_code != 200:
            raise RuntimeError(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
        return r.json()

    def health(self) -> dict:
        """GET /health of the API."""
        return self.client.get(f"{self.base_url}/health").json()

    def segment_slice(
        self, image: np.ndarray, data: bytes, rgb: np.ndarray | None, model: str, uncertainty: bool
    ) -> SliceOut:
        """POST the raw upload to /segment (the API runs its own colour check, so ``rgb`` is unused)."""
        j = self._post("/segment", data, "slice", {"model": model, "uncertainty": uncertainty, "return_maps": True})
        prob = _png(j["probability_png"]).astype(np.float32) / 255.0
        std = _png(j["uncertainty_png"]).astype(np.float32) / 255.0 * 0.5 if j["uncertainty_png"] else None
        return SliceOut(prob, _png(j["mask_png"]) > 127, std, j["uncertain_fraction"], [Flag(**f) for f in j["flags"]])

    def segment_volume(self, vol: Volume, data: bytes, model: str, clean: bool, uncertainty: bool) -> VolumeOut:
        """POST the raw upload to /segment-volume and map the returned NIfTI masks to display layout."""
        j = self._post("/segment-volume", data, "volume", {"model": model, "clean": clean, "uncertainty": uncertainty})
        m = _nifti(j["mask_nifti_gz"])
        mask = to_display(np.asanyarray(m.dataobj) > 0, m.affine)
        var = None
        if j.get("uncertainty_nifti_gz"):
            u = _nifti(j["uncertainty_nifti_gz"])
            var = (to_display(np.asanyarray(u.dataobj).astype(np.float32), u.affine) / 255.0 * 0.5) ** 2
        ratio = j["mirror_ratio"] if j["mirror_ratio"] is not None else float("nan")
        return VolumeOut(
            mask,
            var,
            j["liver_volume_ml"],
            j["slices_with_liver"],
            {int(k): [Flag(**f) for f in v] for k, v in j["slice_flags"].items()},
            ratio,
            j["possibly_flipped"],
        )
