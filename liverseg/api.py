"""FastAPI service for liver segmentation on MRI.

    uvicorn liverseg.api:app --host 0.0.0.0 --port 8000          # docs at http://localhost:8000/docs

Endpoints: ``POST /segment`` (one 2D slice), ``POST /segment-volume`` (NIfTI or a zip of one DICOM series),
``GET /health``, ``GET /model-info``.

Privacy: uploads are parsed in memory only (the multipart spool limit is raised to the request size limit, so
nothing is written to a temporary file), are never logged, and are discarded when the response is sent.
Responses carry ``Cache-Control: no-store``.

Configuration (environment variables):

* ``LIVERSEG_BACKEND``: ``onnx``, ``torch`` or ``auto`` (default: ONNX if the exported files exist, else torch)
* ``LIVERSEG_PRECISION``: ``fp32`` (default, reproduces the published numbers) or ``int8`` (static INT8 ONNX,
  about 1.8x faster, -0.005 Dice on AMOS)
* ``LIVERSEG_MAX_IMAGE_MB`` (default 20), ``LIVERSEG_MAX_VOLUME_MB`` (default 300)
* ``LIVERSEG_THREADS``: onnxruntime intra-op threads (default: all cores)

Research software, not a medical device: not for diagnosis or treatment.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field
from starlette.formparsers import MultiPartParser
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .inference import MODELS, ROOT, load_image_bytes, predict
from .quality import Flag, assess
from .uncertainty import tta_predict
from .volume import load_volume_bytes, nifti_gz_bytes, segment_volume

DISCLAIMER = (
    "Research and portfolio software. Not a medical device and not clinically validated; "
    "do not use for diagnosis or treatment."
)
MB = 1024 * 1024
MAX_IMAGE_BYTES = int(float(os.environ.get("LIVERSEG_MAX_IMAGE_MB", 20)) * MB)
MAX_VOLUME_BYTES = int(float(os.environ.get("LIVERSEG_MAX_VOLUME_MB", 300)) * MB)
LIMITS = {"/segment": MAX_IMAGE_BYTES, "/segment-volume": MAX_VOLUME_BYTES}
MultiPartParser.spool_max_size = max(LIMITS.values()) + MB  # keep uploads in memory, never in a temp file
ModelName = Literal["ours", "baseline"]


# ----------------------------------------------------------------------------- models


class _Models:
    """Loads both models once, with the configured backend and precision."""

    def __init__(self) -> None:
        self.nets: dict = {}
        self.backend = ""
        self.precision = os.environ.get("LIVERSEG_PRECISION", "fp32")

    def load(self) -> None:
        if self.nets:
            return
        from .onnx_backend import load_onnx_model, onnx_path

        want = os.environ.get("LIVERSEG_BACKEND", "auto")
        have_onnx = all(os.path.exists(onnx_path(m, self.precision)) for m in MODELS)
        if want == "onnx" or (want == "auto" and have_onnx):
            threads = int(os.environ["LIVERSEG_THREADS"]) if os.environ.get("LIVERSEG_THREADS") else None
            self.nets = {m: load_onnx_model(m, self.precision, threads=threads) for m in MODELS}
            self.backend = "onnxruntime"
        else:
            if self.precision != "fp32":
                raise RuntimeError("INT8 needs the ONNX backend (LIVERSEG_BACKEND=onnx)")
            from .inference import load_model

            self.nets = {m: load_model(m) for m in MODELS}
            self.backend = "pytorch"


MODELS_LOADED = _Models()


# ----------------------------------------------------------------------------- schemas


class FlagOut(BaseModel):
    """One quality flag."""

    code: str = Field(examples=["high_uncertainty"])
    level: Literal["error", "warning"] = Field(
        description="error: input looks out of range; warning: prediction may be unreliable"
    )
    message: str


class Timing(BaseModel):
    """Server-side timings in milliseconds."""

    decode_ms: float
    inference_ms: float
    total_ms: float


class SegmentResponse(BaseModel):
    """Result of POST /segment."""

    model: ModelName
    backend: str
    precision: str
    width: int
    height: int
    liver_area_percent: float = Field(description="Share of the slice predicted as liver")
    mean_confidence: float | None = Field(description="Mean probability inside the mask (null if no liver)")
    uncertain_fraction: float | None = Field(
        description="Share of the liver region that is unstable under test-time augmentation (null if "
        "uncertainty=false). Above 0.75 the slice is flagged."
    )
    flags: list[FlagOut]
    mask_png: str | None = Field(None, description="Base64 PNG, 0 = background, 255 = liver, input size")
    probability_png: str | None = Field(None, description="Base64 8-bit PNG of the liver probability (x255)")
    uncertainty_png: str | None = Field(None, description="Base64 8-bit PNG of the TTA std (x255 / 0.5)")
    timing: Timing
    disclaimer: str = DISCLAIMER


class VolumeResponse(BaseModel):
    """Result of POST /segment-volume (format=json)."""

    model: ModelName
    backend: str
    precision: str
    liver_volume_ml: float
    shape: list[int] = Field(description="Voxel grid of the input (and of the returned mask)")
    spacing_mm: list[float] = Field(description="Voxel size in mm along (axial slice, row, column)")
    orientation: str = Field(description="Axis codes of the input's voxel order, e.g. LPS")
    n_axial_slices: int
    slices_with_liver: list[int] = Field(description="Axial slice indices (inferior -> superior) with liver")
    mirror_ratio: float | None = Field(description="Liver found in the left-right mirrored scan / as given")
    possibly_flipped: bool
    slice_flags: dict[int, list[FlagOut]] = Field(description="Per-slice warnings (only if uncertainty=true)")
    mask_nifti_gz: str | None = Field(None, description="Base64 gzipped NIfTI mask on the input's grid and affine")
    uncertainty_nifti_gz: str | None = Field(None, description="Base64 gzipped NIfTI of the TTA std, uint8 (x255/0.5)")
    timing: Timing
    disclaimer: str = DISCLAIMER


class Health(BaseModel):
    """Result of GET /health."""

    status: Literal["ok"]
    version: str
    backend: str
    precision: str
    models: list[str]


# ----------------------------------------------------------------------------- app


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    MODELS_LOADED.load()
    yield


app = FastAPI(
    lifespan=_lifespan,
    title="Liver MRI segmentation API",
    version=__version__,
    description="2D U-Net liver segmentation on abdominal T2 MRI, trained mostly on CT with 30 labelled MRI "
    "patients plus synthetic MRI. Uploads are processed in memory and never stored.\n\n"
    f"**{DISCLAIMER}**",
    license_info={"name": "Code: MIT. Model weights: CC BY-NC-SA 4.0 (non-commercial)."},
)


class _LimitUploadSize:
    """Pure ASGI middleware: 413 for request bodies above the per-endpoint limit (checked while streaming)."""

    def __init__(self, inner: ASGIApp) -> None:
        self.inner = inner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limit = LIMITS.get(scope.get("path", "")) if scope["type"] == "http" else None
        if limit is None:
            return await self.inner(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        if int(headers.get(b"content-length", b"0") or 0) > limit:
            return await self._reject(send, limit)
        seen, exceeded, started = 0, False, False

        async def counting_receive() -> Message:
            nonlocal seen, exceeded
            if exceeded:  # stop feeding the app once the limit is passed
                return {"type": "http.disconnect"}
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    exceeded = True
                    return {"type": "http.disconnect"}
            return msg

        async def guarded_send(msg: Message) -> None:
            nonlocal started
            if exceeded:  # the app's own error response is replaced by a 413 below
                return
            started = started or msg["type"] == "http.response.start"
            await send(msg)

        try:
            await self.inner(scope, counting_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not started:
            await self._reject(send, limit)

    @staticmethod
    async def _reject(send: Send, limit: int) -> None:
        body = json.dumps({"detail": f"Upload too large: the limit is {limit // MB} MB."}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})


app.add_middleware(_LimitUploadSize)


@app.middleware("http")
async def _no_store(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def _png_b64(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _flags(fl: list[Flag]) -> list[FlagOut]:
    return [FlagOut(**f.as_dict()) for f in fl]


async def _read(file: UploadFile, limit: int) -> bytes:
    data = await file.read()
    if len(data) > limit:  # also enforced by the middleware; this guards direct calls
        raise HTTPException(413, f"Upload too large: the limit is {limit // MB} MB.")
    if not data:
        raise HTTPException(400, "Empty upload.")
    return data


@app.get("/health", response_model=Health, tags=["service"])
def health() -> Health:
    """Liveness check: models loaded, backend and precision."""
    MODELS_LOADED.load()
    return Health(
        status="ok",
        version=__version__,
        backend=MODELS_LOADED.backend,
        precision=MODELS_LOADED.precision,
        models=list(MODELS_LOADED.nets),
    )


@app.get("/model-info", tags=["service"])
def model_info() -> dict:
    """What the models are, what input they expect, how they were evaluated, and their licences."""
    MODELS_LOADED.load()
    metrics = None
    bench = os.path.join(ROOT, "docs", "benchmark.json")
    if os.path.exists(bench):
        s = json.load(open(bench))["summary"]
        metrics = {
            "dataset": "AMOS22 MRI, 34 patients / 1,863 slices, hospitals unseen in training",
            **{m: {k: round(s[m][k]["mean"], 4) for k in ("dice", "hd95", "assd")} for m in MODELS},
            "units": "per-patient Dice; HD95 / ASSD in pixels at 128 x 128",
        }
    return {
        "name": "liverseg",
        "version": __version__,
        "backend": MODELS_LOADED.backend,
        "precision": MODELS_LOADED.precision,
        "models": {m: {"description": d, "weights": os.path.basename(p)} for m, (d, p) in MODELS.items()},
        "architecture": "2D U-Net, channels (32, 64, 128, 256, 256), GroupNorm(8), SiLU, bilinear upsampling, "
        "4.9 M parameters, 1 input channel, 1 logit output",
        "input": "Axial T2-weighted abdominal MRI at liver level, radiological orientation (liver on the image's "
        "left). 2D: PNG, JPG, BMP, TIFF or DICOM. 3D: NIfTI (.nii, .nii.gz) or a zip of one DICOM series.",
        "preprocessing": "bilinear resize to 128 x 128, per-slice min-max scaling to [-1, 1]",
        "threshold": 0.5,
        "uncertainty": "test-time augmentation: gamma 0.8 / 1.25, zoom 0.92 / 1.08, two combinations, Gaussian "
        "noise; no flips. Mask from the single un-augmented pass.",
        "out_of_scope": [
            "CT",
            "T1-weighted or contrast-enhanced MRI",
            "non-axial slices",
            "paediatric scans",
            "clinical decision-making",
        ],
        "metrics": metrics,
        "limits_mb": {"image": MAX_IMAGE_BYTES // MB, "volume": MAX_VOLUME_BYTES // MB},
        "licences": {"code": "MIT", "weights": "CC BY-NC-SA 4.0 (non-commercial)"},
        "privacy": "Uploads are processed in memory, not logged and not stored.",
        "disclaimer": DISCLAIMER,
    }


@app.post(
    "/segment",
    response_model=SegmentResponse,
    tags=["segmentation"],
    responses={400: {"description": "Unreadable image"}, 413: {"description": "Upload too large"}},
)
async def segment(
    file: Annotated[UploadFile, File(description="One 2D slice: PNG, JPG, BMP, TIFF or DICOM")],
    model: Annotated[ModelName, Query()] = "ours",
    uncertainty: Annotated[bool, Query(description="Run test-time augmentation (about 8x the compute)")] = True,
    return_mask: Annotated[bool, Query()] = True,
    return_maps: Annotated[bool, Query(description="Also return probability and uncertainty maps as PNG")] = False,
) -> SegmentResponse:
    """Segment the liver on one 2D slice, with optional TTA uncertainty and quality flags."""
    t0 = time.perf_counter()
    data = await _read(file, MAX_IMAGE_BYTES)
    try:
        image = load_image_bytes(data)
    except Exception as e:
        raise HTTPException(400, f"Could not read the image: {type(e).__name__}") from e
    if image.ndim != 2 or min(image.shape) < 32:
        raise HTTPException(400, "Expected a single 2D slice of at least 32 x 32 pixels.")
    rgb = None
    if data[128:132] != b"DICM":
        im = Image.open(io.BytesIO(data))
        rgb = np.array(im.convert("RGB")) if im.mode in ("RGB", "RGBA", "P", "CMYK") else None
    t1 = time.perf_counter()

    net = MODELS_LOADED.nets[model]
    if uncertainty:
        tta = tta_predict(net, image)
        prob, std, flags, unc = tta.prob, tta.std, assess(image, tta, rgb), tta.uncertain_fraction()
    else:
        from .quality import check_input

        prob, std, unc = predict(net, image).prob, None, None
        flags = check_input(image, rgb)
        if not (prob > 0.5).any():
            from .quality import Flag

            flags.append(
                Flag("empty_mask", "warning", "No liver found. Check that this is an axial slice at liver level.")
            )
    t2 = time.perf_counter()

    mask = prob > 0.5
    return SegmentResponse(
        model=model,
        backend=MODELS_LOADED.backend,
        precision=MODELS_LOADED.precision,
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        liver_area_percent=round(100 * float(mask.mean()), 3),
        mean_confidence=round(float(prob[mask].mean()), 4) if mask.any() else None,
        uncertain_fraction=None if unc is None else round(unc, 4),
        flags=_flags(flags),
        mask_png=_png_b64(mask.astype(np.uint8) * 255) if return_mask else None,
        probability_png=_png_b64((prob * 255).round().astype(np.uint8)) if return_maps else None,
        uncertainty_png=_png_b64((np.clip(std / 0.5, 0, 1) * 255).round().astype(np.uint8))
        if (return_maps and std is not None)
        else None,
        timing=Timing(
            decode_ms=round(1000 * (t1 - t0), 1),
            inference_ms=round(1000 * (t2 - t1), 1),
            total_ms=round(1000 * (time.perf_counter() - t0), 1),
        ),
    )


@app.post(
    "/segment-volume",
    tags=["segmentation"],
    responses={
        200: {
            "model": VolumeResponse,
            "content": {"application/gzip": {"description": "NIfTI mask when format=nifti"}},
        },
        400: {"description": "Unreadable volume"},
        413: {"description": "Upload too large"},
    },
)
async def segment_volume_endpoint(
    file: Annotated[UploadFile, File(description="NIfTI (.nii / .nii.gz) or a .zip of one DICOM series")],
    model: Annotated[ModelName, Query()] = "ours",
    clean: Annotated[bool, Query(description="Keep the largest 3D component and fill holes")] = True,
    uncertainty: Annotated[bool, Query(description="TTA on liver slices + per-slice flags (about 8x slower)")] = False,
    return_mask: Annotated[bool, Query(description="Include the mask as base64 NIfTI in the JSON")] = True,
    format: Annotated[
        Literal["json", "nifti"],
        Query(description="nifti: return the mask file itself, with the volume in the X-Liver-Volume-mL header"),
    ] = "json",
) -> Response:
    """Segment a 3D volume, measure the liver volume and return the mask on the input grid."""
    t0 = time.perf_counter()
    data = await _read(file, MAX_VOLUME_BYTES)
    try:
        vol = load_volume_bytes(data)
    except Exception as e:
        raise HTTPException(400, f"Could not read the volume: {e}") from e
    del data
    if vol.display.shape[0] > 1000:
        raise HTTPException(400, "Too many axial slices (limit 1000).")
    t1 = time.perf_counter()
    res = segment_volume(MODELS_LOADED.nets[model], vol, clean=clean, uncertainty=uncertainty)
    t2 = time.perf_counter()

    if format == "nifti":
        return Response(
            nifti_gz_bytes(res.mask, vol),
            media_type="application/gzip",
            headers={
                "Content-Disposition": f'attachment; filename="liver_mask_{model}.nii.gz"',
                "X-Liver-Volume-mL": f"{res.volume_ml:.1f}",
                "X-Possibly-Flipped": str(res.possibly_flipped).lower(),
                "X-Disclaimer": "Research software, not a medical device",
            },
        )
    std_b64 = None
    if uncertainty and res.var is not None:
        std8 = (np.clip(np.sqrt(res.var) / 0.5, 0, 1) * 255).round().astype(np.uint8)
        std_b64 = base64.b64encode(nifti_gz_bytes(std8, vol)).decode()
    out = VolumeResponse(
        model=model,
        backend=MODELS_LOADED.backend,
        precision=MODELS_LOADED.precision,
        liver_volume_ml=round(res.volume_ml, 2),
        shape=list(vol.shape),
        spacing_mm=[round(s, 4) for s in vol.spacing],
        orientation="".join(vol.axcodes),
        n_axial_slices=res.n_slices,
        slices_with_liver=res.slices_with_liver,
        mirror_ratio=None if res.mirror_ratio != res.mirror_ratio else round(res.mirror_ratio, 3),
        possibly_flipped=res.possibly_flipped,
        slice_flags={k: _flags(v) for k, v in res.slice_flags.items()},
        mask_nifti_gz=base64.b64encode(nifti_gz_bytes(res.mask, vol)).decode() if return_mask else None,
        uncertainty_nifti_gz=std_b64,
        timing=Timing(
            decode_ms=round(1000 * (t1 - t0), 1),
            inference_ms=round(1000 * (t2 - t1), 1),
            total_ms=round(1000 * (time.perf_counter() - t0), 1),
        ),
    )
    return JSONResponse(out.model_dump())


def decode_png(b64: str) -> np.ndarray:
    """Helper for clients: base64 PNG from a response -> uint8 array."""
    a = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("not a PNG")
    return a
