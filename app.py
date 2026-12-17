"""Gradio web app: segment the liver on a 2D MRI slice or a whole 3D volume (NIfTI or DICOM series)."""

import hashlib
import html
import json
import os
import tempfile

import gradio as gr
import numpy as np
from PIL import Image

from liverseg.backends import ApiBackend, LocalBackend
from liverseg.inference import _is_dicom, dice, load_image_bytes
from liverseg.quality import Flag
from liverseg.visualize import (
    AMBER,
    TEAL,
    confidence_overlay,
    coronal_overlay,
    mask_overlay,
    uncertainty_overlay,
)
from liverseg.volume import load_volume, save_mask_nifti

HERE = os.path.dirname(os.path.abspath(__file__))
EX_DIR = os.path.join(HERE, "examples")
# LIVERSEG_API_URL set (docker-compose): the UI calls the FastAPI service. Otherwise the models run in-process.
API_URL = os.environ.get("LIVERSEG_API_URL")
BACKEND = ApiBackend(API_URL) if API_URL else LocalBackend()
EXAMPLES = json.load(open(os.path.join(EX_DIR, "examples.json")))
MAX_SLICES = 400


def _hash(gray: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(gray, dtype=np.uint8).tobytes()).hexdigest()


# ground truth of the bundled examples, found by pixel hash (Gradio renames uploaded files)
GROUND_TRUTH = {}
for ex in EXAMPLES:
    img = np.array(Image.open(os.path.join(EX_DIR, ex["image"])).convert("L"))
    gt = np.array(Image.open(os.path.join(EX_DIR, ex["mask"])).convert("L")) > 127
    GROUND_TRUTH[_hash(img)] = (gt, ex)

_STYLE = {
    "error": ("#fdecea", "#b3261e", "⛔"),
    "warning": ("#fff4e0", "#8a5300", "⚠️"),
    "ok": ("#e8f5ee", "#1e6b45", "✅"),
}


def flags_html(flags: list[Flag], ok_text: str = "No quality issues detected.") -> str:
    """Coloured banners: red for input errors, amber for warnings, green if there is nothing to report."""
    if not flags:
        items = [("ok", ok_text)]
    else:
        items = [(f.level, ("Input looks out of range: " if f.level == "error" else "") + f.message) for f in flags]
    out = []
    for level, text in items:
        bg, fg, icon = _STYLE[level]
        out.append(
            f'<div style="background:{bg};color:{fg};padding:8px 12px;border-radius:6px;margin:4px 0;'
            f'font-size:0.95em">{icon} {html.escape(text)}</div>'
        )
    return "".join(out)


def _rgb(path: str) -> np.ndarray | None:
    """The upload's colour channels, if it has any (for the colour-photo check)."""
    if _is_dicom(path):
        return None
    try:
        im = Image.open(path)
        return np.array(im.convert("RGB")) if im.mode in ("RGB", "RGBA", "P", "CMYK") else None
    except OSError:
        return None


def run(path: str | None, compare: bool) -> tuple:
    """2D tab: segment one slice with our model (with TTA) and optionally the baseline."""
    if not path:
        raise gr.Error("Upload an image or pick an example.")
    with open(path, "rb") as f:
        data = f.read()
    image = load_image_bytes(data)
    if image.ndim != 2 or min(image.shape) < 32:
        raise gr.Error("Please give a single 2D slice of at least 32 x 32 pixels.")

    gt, ex = None, None
    if image.max() <= 255:
        hit = GROUND_TRUTH.get(_hash(image.astype(np.uint8)))
        if hit and hit[0].shape == image.shape:
            gt, ex = hit

    try:
        ours = BACKEND.segment_slice(image, data, _rgb(path), "ours", uncertainty=True)
        base = BACKEND.segment_slice(image, data, None, "baseline", uncertainty=False) if compare else None
    except RuntimeError as e:
        raise gr.Error(str(e)) from e
    assert ours.std is not None and ours.uncertain_fraction is not None  # requested with uncertainty=True
    conf = float(ours.prob[ours.mask].mean()) if ours.mask.any() else float("nan")
    lines = [
        f"**Ours:** liver covers **{100 * ours.mask.mean():.1f}%** of the slice · mean confidence inside the "
        f"mask **{conf:.2f}** · TTA-unstable region **{100 * ours.uncertain_fraction:.0f}%** of the liver"
    ]
    base_img = None
    if base is not None:
        base_img = mask_overlay(image, base.prob, AMBER, gt, mask=base.mask)
        lines.append(f"**Baseline:** liver covers **{100 * base.mask.mean():.1f}%** of the slice")
    if gt is not None and ex is not None:
        txt = f"Ground truth available ({ex['note']}). Dice: **ours {dice(ours.mask, gt):.3f}**"
        if base is not None:
            txt += f" · baseline {dice(base.mask, gt):.3f}"
        lines.append(txt + ". The dashed white line is the ground truth.")
    lines.append(f"*Backend: {BACKEND.name}.*")
    return (
        mask_overlay(image, ours.prob, TEAL, gt, mask=ours.mask),
        confidence_overlay(image, ours.prob),
        uncertainty_overlay(image, ours.std),
        gr.update(value=base_img, visible=compare),
        flags_html(ours.flags),
        "\n\n".join(lines),
    )


def run_volume(path: str | None, model_name: str, clean: bool, uncertainty: bool) -> tuple:
    """3D tab: segment a NIfTI / DICOM-zip volume, measure the liver and prepare the viewer."""
    if not path:
        raise gr.Error("Upload a NIfTI file (.nii / .nii.gz) or a zip of one DICOM series.")
    try:
        vol = load_volume(path)
    except Exception as e:
        raise gr.Error(f"Could not read the volume: {e}") from e
    if vol.display.shape[0] > MAX_SLICES:
        raise gr.Error(f"The volume has {vol.display.shape[0]} axial slices; the demo accepts up to {MAX_SLICES}.")
    with open(path, "rb") as f:
        data = f.read()
    try:
        res = BACKEND.segment_volume(vol, data, model_name, clean, uncertainty)
    except RuntimeError as e:
        raise gr.Error(str(e)) from e

    out_dir = tempfile.mkdtemp(prefix="liverseg_")  # Gradio serves this file for download; nothing is kept
    mask_path = save_mask_nifti(res.mask, vol, os.path.join(out_dir, f"liver_mask_{model_name}.nii.gz"))

    z, h, _ = res.mask.shape
    if res.slices_with_liver:
        k = res.slices_with_liver[len(res.slices_with_liver) // 2]
        row = int(round(np.nonzero(res.mask)[1].mean()))
        span = f"slices {res.slices_with_liver[0]}–{res.slices_with_liver[-1]}"
        lines = [
            f"### Liver volume: **{res.volume_ml:,.0f} mL**",
            f"Liver found on **{len(res.slices_with_liver)} of {z}** axial slices ({span}).",
        ]
    else:
        k, row = z // 2, h // 2
        lines = [
            "### No liver found",
            "Check that this is an axial abdominal MRI (T2-weighted works best) that covers the liver.",
        ]
    if uncertainty and res.slices_with_liver:
        n = len(res.slice_flags)
        lines.append(
            f"**{n}** of {len(res.slices_with_liver)} liver slices flagged as uncertain"
            + (f": {', '.join(map(str, sorted(res.slice_flags)))}." if n else ".")
        )
    sz, sy, sx = vol.spacing
    lines.append(
        f"Voxel spacing {sx:.2f} × {sy:.2f} × {sz:.2f} mm · stored orientation {''.join(vol.axcodes)} "
        f"({vol.source.upper()}) · model: {model_name}" + (" · largest component + hole filling" if clean else "")
    )
    if sz > 5:
        lines.append(f"*Slices are {sz:.1f} mm apart, so the volume is a coarse estimate.*")

    banners = []
    if res.possibly_flipped:
        banners.append(
            _banner(
                "warning",
                f"The scan may be flipped left-right: the model finds "
                f"{res.mirror_ratio:.1f}× more liver in the mirrored scan. Check the orientation; "
                "the volume below is probably wrong.",
            )
        )
    state = {"vol": vol, "res": res}
    return (
        state,
        gr.update(maximum=z - 1, value=k),
        gr.update(maximum=h - 1, value=row),
        *_views(state, k, row),
        mask_path,
        "".join(banners),
        "\n\n".join(lines),
    )


def _banner(level: str, text: str) -> str:
    bg, fg, icon = _STYLE[level]
    return (
        f'<div style="background:{bg};color:{fg};padding:8px 12px;border-radius:6px;margin:4px 0">'
        f"{icon} {html.escape(text)}</div>"
    )


def _views(state: dict | None, k: float, row: float) -> tuple:
    if not state:
        return None, None, None, ""
    vol, res = state["vol"], state["res"]
    k, row = int(k), int(row)
    axial = mask_overlay(vol.display[k], None, TEAL, mask=res.mask[k])
    coronal = coronal_overlay(vol.display, res.mask, row, vol.spacing, axial_index=k)
    unc = uncertainty_overlay(vol.display[k], np.sqrt(res.var[k])) if res.var is not None else None
    if res.var is None:
        note = ""
    elif k in res.slice_flags:
        note = flags_html(res.slice_flags[k])
    elif k in res.slices_with_liver:
        note = flags_html([], f"Slice {k}: no quality issues detected.")
    else:
        note = ""
    return axial, coronal, unc, note


INTRO = """
# Liver segmentation on MRI with very few labels
A 2D U-Net that segments the liver on **abdominal MRI** while trained mostly on **CT**, plus only **30 labelled MRI
patients** and diffusion-generated synthetic MRI. Upload an **axial T2-weighted MRI slice** (PNG, JPG or DICOM) or click
an example, or switch to **3D volume** to segment a whole scan and measure the liver volume in mL. The examples are
from **AMOS22**, hospitals the model never saw in training.

⚠️ *Research and portfolio demo. Not a medical device; do not use for diagnosis or treatment.*
"""

HELP = """
**Teal**: our prediction · **Confidence map**: yellow = sure it is liver, light-blue line = uncertain band (0.2–0.8) ·
**Uncertainty (TTA)**: how much the probability changes under small intensity and scale perturbations
(bright = unstable) · **Amber**: baseline, the same U-Net trained without synthetic MRI and GIN.
Quality checks: a red banner means the input does not look like an MRI slice; an amber banner means the
prediction may be unreliable. The model expects axial T2 slices at liver level in radiological orientation;
other sequences or CT are out of scope, and the checks cannot always tell them apart.
"""

VOLUME_HELP = """
Upload a **NIfTI** file (`.nii`, `.nii.gz`) or a **zip of one DICOM series**. The scan is reoriented to radiological
view, each axial slice is segmented, and the result is cleaned in 3D (largest connected component, holes filled).
The liver volume is the voxel count times the voxel size. A mirrored pass checks for left-right flipped scans; the
optional uncertainty pass (test-time augmentation) flags unstable slices. Use the sliders to move through the scan;
the white line on the coronal view marks the axial slice shown. Uploads are processed in memory and not stored.
"""

with gr.Blocks(title="Liver MRI segmentation") as demo:
    gr.Markdown(INTRO)
    with gr.Tabs():
        with gr.Tab("2D slice"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.File(
                        label="MRI slice (PNG, JPG, DICOM)",
                        type="filepath",
                        file_types=[".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"],
                    )
                    compare = gr.Checkbox(value=True, label="Also show the baseline")
                    btn = gr.Button("Segment", variant="primary")
                    gr.Examples(
                        examples=[[os.path.join(EX_DIR, e["image"]), True] for e in EXAMPLES],
                        example_labels=[e["label"] for e in EXAMPLES],
                        inputs=[inp, compare],
                        label="AMOS examples (unseen hospitals)",
                    )
                with gr.Column(scale=2):
                    qc = gr.HTML()
                    with gr.Row():
                        out_ours = gr.Image(label="Ours: predicted liver")
                        out_base = gr.Image(label="Baseline: predicted liver")
                    with gr.Row():
                        out_conf = gr.Image(label="Ours: confidence map")
                        out_unc = gr.Image(label="Ours: uncertainty (TTA)")
                    info = gr.Markdown()
            gr.Markdown(HELP)
        with gr.Tab("3D volume"):
            vstate = gr.State(None, time_to_live=1800)  # free the volume after 30 min
            with gr.Row():
                with gr.Column(scale=1):
                    vinp = gr.File(
                        label="Volume (.nii, .nii.gz, or .zip of a DICOM series)",
                        type="filepath",
                        file_types=[".nii", ".gz", ".zip"],
                    )
                    vmodel = gr.Radio(["ours", "baseline"], value="ours", label="Model")
                    vclean = gr.Checkbox(value=True, label="3D clean-up (largest component, fill holes)")
                    vunc = gr.Checkbox(value=True, label="Uncertainty + per-slice quality flags (TTA, slower)")
                    vbtn = gr.Button("Segment volume", variant="primary")
                    vqc = gr.HTML()
                    vinfo = gr.Markdown()
                    vfile = gr.File(label="Liver mask (NIfTI, same grid as the input)")
                with gr.Column(scale=2):
                    with gr.Row():
                        vax = gr.Image(label="Axial")
                        vcor = gr.Image(label="Coronal")
                        vun = gr.Image(label="Axial uncertainty (TTA)")
                    kslider = gr.Slider(0, 1, value=0, step=1, label="Axial slice (inferior → superior)")
                    vslice = gr.HTML()
                    rslider = gr.Slider(0, 1, value=0, step=1, label="Coronal plane (anterior → posterior)")
            gr.Markdown(VOLUME_HELP)

    outputs = [out_ours, out_conf, out_unc, out_base, qc, info]
    btn.click(run, [inp, compare], outputs)
    inp.change(lambda p, c: run(p, c) if p else (None, None, None, gr.update(), "", ""), [inp, compare], outputs)
    view_out = [vax, vcor, vun, vslice]
    vbtn.click(run_volume, [vinp, vmodel, vclean, vunc], [vstate, kslider, rslider, *view_out, vfile, vqc, vinfo])
    kslider.change(_views, [vstate, kslider, rslider], view_out, show_progress="hidden")
    rslider.change(_views, [vstate, kslider, rslider], view_out, show_progress="hidden")

if __name__ == "__main__":
    demo.launch()
