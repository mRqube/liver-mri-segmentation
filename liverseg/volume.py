"""3D volumes: load NIfTI or a DICOM series, segment slice by slice, clean up in 3D, measure liver volume.

Orientation convention
----------------------
Every volume is converted to a stack of axial slices in *radiological display orientation*, the same
orientation as the 2D training slices:

    display[z, row, col]   z: inferior -> superior, row: anterior -> posterior, col: patient right -> left

so the liver appears on the left of each slice. ``to_display`` / ``from_display`` convert between the
file's own voxel order and this layout without resampling, so a predicted mask can be written back on
exactly the input grid.
"""

from __future__ import annotations

import gzip
import io
import os
import zipfile
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING

import cv2
import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from scipy import ndimage

from .inference import Model, forward_probs, preprocess

if TYPE_CHECKING:
    from pydicom.dataset import Dataset

RAS = axcodes2ornt("RAS")
FLIP_RATIO = 1.2  # mirrored volume gives >= 20 % more liver than the volume as given -> probably flipped
MAX_ZIP_BYTES = 1024**3  # refuse DICOM zips that unpack to more than 1 GiB
MAX_ZIP_FILES = 5000


@dataclass
class Volume:
    """An image volume in radiological display layout ``(z, row, col)`` plus what is needed to undo it."""

    display: np.ndarray  # float32 (Z, H, W)
    affine: np.ndarray  # 4x4 voxel -> RAS world (mm) of the *original* voxel grid
    shape: tuple[int, int, int]  # original voxel-grid shape
    spacing: tuple[float, float, float]  # mm, in display order (z, row, col)
    source: str = ""  # "nifti" or "dicom"
    axcodes: tuple[str, str, str] = ("R", "A", "S")  # orientation of the original voxel axes

    @property
    def voxel_volume_ml(self) -> float:
        """Volume of one voxel in mL."""
        return float(np.prod(self.spacing)) / 1000.0


@dataclass
class VolumeResult:
    """Output of :func:`segment_volume`, in display layout (z, row, col)."""

    prob: np.ndarray  # float32 (Z, H, W) liver probability, display layout
    mask: np.ndarray  # bool (Z, H, W) after 3D post-processing
    raw_mask: np.ndarray  # bool (Z, H, W) thresholded at 0.5, before post-processing
    volume_ml: float
    slices_with_liver: list[int] = field(default_factory=list)
    mirror_ratio: float = float("nan")  # liver found in the left-right mirrored volume / liver found as given
    var: np.ndarray | None = None  # float32 (Z, H, W) TTA variance, if uncertainty was requested
    slice_flags: dict[int, list] = field(default_factory=dict)  # slice index -> list of quality Flags

    @property
    def possibly_flipped(self) -> bool:
        """True if the mirrored scan explains the liver much better (see ``FLIP_RATIO``)."""
        return bool(self.mirror_ratio >= FLIP_RATIO)

    @property
    def n_slices(self) -> int:
        """Number of axial slices."""
        return int(self.prob.shape[0])


# ----------------------------------------------------------------------------- orientation


def to_display(data: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Reorder a 3D array from its file voxel order to radiological display layout (z, row, col)."""
    ras = apply_orientation(data, ornt_transform(io_orientation(affine), RAS))
    # RAS: i left->right, j posterior->anterior, k inferior->superior
    return np.ascontiguousarray(ras[::-1, ::-1, :].transpose(2, 1, 0))


def from_display(display: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Exact inverse of :func:`to_display`."""
    ras = display.transpose(2, 1, 0)[::-1, ::-1, :]
    return np.ascontiguousarray(apply_orientation(ras, ornt_transform(RAS, io_orientation(affine))))


def _display_spacing(affine: np.ndarray) -> tuple[float, float, float]:
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(0))  # mm per original voxel axis
    ornt = io_orientation(affine)  # ornt[i, 0] = RAS axis that original axis i maps to
    by_ras = np.empty(3)
    by_ras[ornt[:, 0].astype(int)] = zooms
    return float(by_ras[2]), float(by_ras[1]), float(by_ras[0])  # (S, A, R) == (z, row, col)


def _make_volume(data: np.ndarray, affine: np.ndarray, source: str) -> Volume:
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {data.shape}")
    return Volume(
        display=to_display(data.astype(np.float32), affine),
        affine=affine,
        shape=(int(data.shape[0]), int(data.shape[1]), int(data.shape[2])),
        spacing=_display_spacing(affine),
        source=source,
        axcodes=tuple(nib.aff2axcodes(affine)),
    )


# ----------------------------------------------------------------------------- loading


def load_nifti(path: str) -> Volume:
    """Load a .nii / .nii.gz file."""
    img = nib.load(path)
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(f"{path} is not a NIfTI image")
    return _make_volume(np.asanyarray(img.dataobj), img.affine, "nifti")


def _read_zip(src: str | IO[bytes]) -> list:
    """DICOM datasets from a zip given as a path or a file-like object (members are read into memory)."""
    import pydicom

    datasets = []
    with zipfile.ZipFile(src) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if len(infos) > MAX_ZIP_FILES or sum(i.file_size for i in infos) > MAX_ZIP_BYTES:
            raise ValueError("zip is too large")
        for info in infos:
            raw = z.read(info)  # read into memory only, never extracted to disk
            try:
                datasets.append(pydicom.dcmread(io.BytesIO(raw)))
            except Exception:  # noqa: BLE001 - non-DICOM files in the zip are skipped
                continue
    return datasets


def _read_dir(path: str) -> list:
    import pydicom

    datasets = []
    for root, _, files in os.walk(path):
        for f in sorted(files):
            try:
                datasets.append(pydicom.dcmread(os.path.join(root, f)))
            except Exception:  # noqa: BLE001
                continue
    return datasets


def dicom_series_to_array(datasets: list) -> tuple[np.ndarray, np.ndarray]:
    """Stack one DICOM series into a voxel array (col, row, slice) and its RAS affine."""
    ds = [d for d in datasets if "PixelData" in d and "ImagePositionPatient" in d and "ImageOrientationPatient" in d]
    if not ds:
        raise ValueError("no DICOM images with position and orientation found")
    series: dict[str, list] = {}
    for d in ds:
        series.setdefault(str(getattr(d, "SeriesInstanceUID", "")), []).append(d)
    ds = max(series.values(), key=len)  # several series in one upload: take the largest one

    iop = np.array(ds[0].ImageOrientationPatient, dtype=float)
    row_dir, col_dir = iop[:3], iop[3:]  # direction of increasing column index, of increasing row index
    normal = np.cross(row_dir, col_dir)
    ds.sort(key=lambda d: float(np.dot(np.array(d.ImagePositionPatient, dtype=float), normal)))
    if any(d.pixel_array.ndim != 2 for d in ds):
        raise ValueError("multi-frame DICOM is not supported; export the series as single-frame files or NIfTI")

    dr, dc = (float(v) for v in ds[0].PixelSpacing)  # spacing between rows, between columns
    pos = [np.array(d.ImagePositionPatient, dtype=float) for d in ds]
    if len(ds) > 1:
        step = (pos[-1] - pos[0]) / (len(ds) - 1)
    else:
        step = normal * float(getattr(ds[0], "SliceThickness", 1.0) or 1.0)

    def _slice(d: Dataset) -> np.ndarray:
        a = d.pixel_array.astype(np.float32)
        return a * float(getattr(d, "RescaleSlope", 1) or 1) + float(getattr(d, "RescaleIntercept", 0) or 0)

    data = np.stack([_slice(d).T for d in ds], axis=2)  # (col, row, slice)
    lps = np.eye(4)
    lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3] = row_dir * dc, col_dir * dr, step, pos[0]
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps  # DICOM LPS world -> NIfTI RAS world
    return data, affine


def load_dicom_series(path: str) -> Volume:
    """Load a DICOM series from a .zip file or a folder."""
    datasets = _read_zip(path) if zipfile.is_zipfile(path) else _read_dir(path)
    data, affine = dicom_series_to_array(datasets)
    return _make_volume(data, affine, "dicom")


def load_volume(path: str) -> Volume:
    """Load ``.nii`` / ``.nii.gz``, or a DICOM series given as a ``.zip`` or a folder."""
    low = path.lower()
    if low.endswith((".nii", ".nii.gz")):
        return load_nifti(path)
    if os.path.isdir(path) or zipfile.is_zipfile(path):
        return load_dicom_series(path)
    raise ValueError("unsupported volume format: use .nii, .nii.gz, or a zip/folder of DICOM files")


def load_volume_bytes(data: bytes) -> Volume:
    """Load a volume from bytes in memory: ``.nii``, gzipped ``.nii.gz``, or a ``.zip`` of one DICOM series.

    Nothing is written to disk. Gzip and zip contents are capped at ``MAX_ZIP_BYTES`` when unpacked.
    """
    if data[:2] == b"\x1f\x8b":  # gzip: decompress with a cap, so a small "bomb" cannot exhaust memory
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
            data = g.read(MAX_ZIP_BYTES + 1)
        if len(data) > MAX_ZIP_BYTES:
            raise ValueError("volume is too large when decompressed")
    if len(data) >= 348 and data[344:348] == b"n+1\x00":
        img = nib.Nifti1Image.from_bytes(data)
        return _make_volume(np.asanyarray(img.dataobj), img.affine, "nifti")
    if len(data) >= 540 and data[4:8] == b"n+2\x00":
        img = nib.Nifti2Image.from_bytes(data)
        return _make_volume(np.asanyarray(img.dataobj), img.affine, "nifti")
    if zipfile.is_zipfile(io.BytesIO(data)):
        arr, affine = dicom_series_to_array(_read_zip(io.BytesIO(data)))
        return _make_volume(arr, affine, "dicom")
    raise ValueError("unsupported volume format: use a single-file .nii / .nii.gz, or a zip of DICOM files")


# ----------------------------------------------------------------------------- segmentation


def predict_slices(net: Model, slices: np.ndarray, batch_size: int = 16) -> np.ndarray:
    """Liver probability for each 2D slice of ``slices`` (Z, H, W), identical to calling ``predict`` per slice."""
    z, h, w = slices.shape
    out = np.empty((z, h, w), np.float32)
    for s in range(0, z, batch_size):
        p = forward_probs(net, np.stack([preprocess(sl) for sl in slices[s : s + batch_size]]))
        for k, pk in enumerate(p):
            out[s + k] = cv2.resize(pk, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def postprocess(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 3D connected component (6-connectivity), then fill holes in 3D and in each axial slice."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    out = lab == int(np.argmax(sizes))
    out = ndimage.binary_fill_holes(out)
    for k in range(out.shape[0]):
        if out[k].any():
            out[k] = ndimage.binary_fill_holes(out[k])
    return out


def orientation_check(net: Model, display: np.ndarray, prob: np.ndarray, batch_size: int = 16) -> float:
    """Ratio of liver found in the left-right mirrored volume to liver found in the volume as given.

    A model trained on radiological orientation finds far less liver in a flipped scan, so a ratio above
    ``FLIP_RATIO`` suggests the input's left-right orientation is wrong. On the 34 AMOS patients the ratio is
    0.13-0.73 as given and 1.4-7.7 when mirrored.
    """
    mirrored = predict_slices(net, np.ascontiguousarray(display[:, :, ::-1]), batch_size)
    return float((mirrored > 0.5).sum()) / max(float((prob > 0.5).sum()), 1.0)


def segment_volume(
    net: Model,
    vol: Volume,
    batch_size: int = 16,
    clean: bool = True,
    uncertainty: bool = False,
    check_orientation: bool = True,
) -> VolumeResult:
    """Segment every axial slice, clean the mask in 3D and measure the liver volume.

    ``uncertainty=True`` also runs test-time augmentation on the slices that contain liver (about 8x slower) and
    fills ``var`` and ``slice_flags``. ``check_orientation`` adds one mirrored pass to detect flipped scans.
    """
    from .quality import check_prediction
    from .uncertainty import tta_batch

    prob = predict_slices(net, vol.display, batch_size)
    raw = prob > 0.5
    mask = postprocess(raw) if clean else raw
    res = VolumeResult(
        prob=prob,
        mask=mask,
        raw_mask=raw,
        volume_ml=float(mask.sum()) * vol.voxel_volume_ml,
        slices_with_liver=[int(k) for k in np.nonzero(mask.any(axis=(1, 2)))[0]],
    )
    if check_orientation:
        res.mirror_ratio = orientation_check(net, vol.display, prob, batch_size)
    if uncertainty:
        res.var = np.zeros_like(prob)
        ks = res.slices_with_liver  # slices outside the cleaned liver only hold blobs that post-processing removed
        for s in range(0, len(ks), 8):
            chunk = ks[s : s + 8]
            for k, r in zip(chunk, tta_batch(net, [vol.display[k] for k in chunk]), strict=True):
                res.var[k] = r.var
                flags = [f for f in check_prediction(r) if f.code != "empty_mask"]
                if flags:
                    res.slice_flags[int(k)] = flags
    return res


def mask_volume_ml(mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    """Volume of a binary mask in mL, given the voxel spacing in mm."""
    return float(mask.sum()) * float(np.prod(spacing)) / 1000.0


def to_nifti(array: np.ndarray, vol: Volume, dtype: type = np.uint8) -> nib.Nifti1Image:
    """A display-layout array put back on the input's voxel grid and affine."""
    img = nib.Nifti1Image(from_display(array.astype(dtype), vol.affine), vol.affine)
    img.header.set_data_dtype(dtype)
    img.set_qform(vol.affine, code=1)
    img.set_sform(vol.affine, code=1)
    return img


def save_mask_nifti(mask: np.ndarray, vol: Volume, path: str) -> str:
    """Write a display-layout mask back on the input's voxel grid and affine (uint8, 1 = liver)."""
    nib.save(to_nifti(mask, vol), path)
    return path


def nifti_gz_bytes(array: np.ndarray, vol: Volume, dtype: type = np.uint8) -> bytes:
    """Like :func:`save_mask_nifti`, as gzipped NIfTI bytes in memory."""
    return gzip.compress(to_nifti(array, vol, dtype).to_bytes(), compresslevel=6)
