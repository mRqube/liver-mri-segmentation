"""Gradio web app: segment the liver on a 2D MRI slice or a whole 3D volume (NIfTI or DICOM series)."""
import hashlib
import json
import os
import tempfile

import gradio as gr
import numpy as np
import torch
from PIL import Image

from liverseg.inference import dice, load_image, load_model, predict
from liverseg.visualize import AMBER, TEAL, confidence_overlay, coronal_overlay, mask_overlay
from liverseg.volume import load_volume, save_mask_nifti, segment_volume

HERE = os.path.dirname(os.path.abspath(__file__))
EX_DIR = os.path.join(HERE, "examples")
torch.set_num_threads(max(1, os.cpu_count() or 1))

NETS = {name: load_model(name) for name in ("ours", "baseline")}
EXAMPLES = json.load(open(os.path.join(EX_DIR, "examples.json")))


def _hash(gray: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(gray, dtype=np.uint8).tobytes()).hexdigest()


# ground truth of the bundled examples, found by pixel hash (Gradio renames uploaded files)
GROUND_TRUTH = {}
for ex in EXAMPLES:
    img = np.array(Image.open(os.path.join(EX_DIR, ex["image"])).convert("L"))
    gt = np.array(Image.open(os.path.join(EX_DIR, ex["mask"])).convert("L")) > 127
    GROUND_TRUTH[_hash(img)] = (gt, ex)


def run(path, compare):
    if not path:
        raise gr.Error("Upload an image or pick an example.")
    image = load_image(path)
    if image.ndim != 2 or min(image.shape) < 32:
        raise gr.Error("Please give a single 2D slice of at least 32 x 32 pixels.")

    gt, ex = None, None
    if image.max() <= 255:
        hit = GROUND_TRUTH.get(_hash(image.astype(np.uint8)))
        if hit and hit[0].shape == image.shape:
            gt, ex = hit

    ours = predict(NETS["ours"], image)
    lines = [f"**Ours:** liver covers **{ours.area_percent:.1f}%** of the slice · mean confidence inside the mask "
             f"**{ours.mean_confidence:.2f}** · uncertain band **{ours.uncertain_percent:.1f}%** of the mask"]
    base_img = None
    if compare:
        base = predict(NETS["baseline"], image)
        base_img = mask_overlay(image, base.prob, AMBER, gt)
        lines.append(f"**Baseline:** liver covers **{base.area_percent:.1f}%** of the slice")
    if gt is not None:
        txt = f"Ground truth available ({ex['note']}). Dice: **ours {dice(ours.mask, gt):.3f}**"
        if compare:
            txt += f" · baseline {dice(base.mask, gt):.3f}"
        lines.append(txt + ". The dashed white line is the ground truth.")
    elif not ours.mask.any():
        lines.append("No liver found. Check that this is an axial abdominal MRI slice at liver level, "
                     "with the patient's right on the image's left.")
    return (mask_overlay(image, ours.prob, TEAL, gt), confidence_overlay(image, ours.prob),
            gr.update(value=base_img, visible=compare), "\n\n".join(lines))


MAX_SLICES = 400


def run_volume(path, model_name, clean):
    if not path:
        raise gr.Error("Upload a NIfTI file (.nii / .nii.gz) or a zip of one DICOM series.")
    try:
        vol = load_volume(path)
    except Exception as e:  # noqa: BLE001 - shown to the user
        raise gr.Error(f"Could not read the volume: {e}") from e
    if vol.display.shape[0] > MAX_SLICES:
        raise gr.Error(f"The volume has {vol.display.shape[0]} axial slices; the demo accepts up to {MAX_SLICES}.")
    res = segment_volume(NETS[model_name], vol, clean=clean)

    out_dir = tempfile.mkdtemp(prefix="liverseg_")  # Gradio serves this file for download; nothing is kept
    mask_path = save_mask_nifti(res.mask, vol, os.path.join(out_dir, f"liver_mask_{model_name}.nii.gz"))

    z, h, _ = res.mask.shape
    if res.slices_with_liver:
        k = res.slices_with_liver[len(res.slices_with_liver) // 2]
        row = int(round(np.nonzero(res.mask)[1].mean()))
        span = f"slices {res.slices_with_liver[0]}–{res.slices_with_liver[-1]}"
        lines = [f"### Liver volume: **{res.volume_ml:,.0f} mL**",
                 f"Liver found on **{len(res.slices_with_liver)} of {z}** axial slices ({span})."]
    else:
        k, row = z // 2, h // 2
        lines = ["### No liver found",
                 "Check that this is an axial abdominal MRI (T2-weighted works best) that covers the liver."]
    sz, sy, sx = vol.spacing
    lines.append(f"Voxel spacing {sx:.2f} × {sy:.2f} × {sz:.2f} mm · stored orientation {''.join(vol.axcodes)} "
                 f"({vol.source.upper()}) · model: {model_name}" + (" · largest component + hole filling" if clean else ""))
    if sz > 5:
        lines.append(f"*Slices are {sz:.1f} mm apart, so the volume is a coarse estimate.*")
    state = {"vol": vol, "res": res}
    return (state, gr.update(maximum=z - 1, value=k), gr.update(maximum=h - 1, value=row),
            *_views(state, k, row), mask_path, "\n\n".join(lines))


def _views(state, k, row):
    if not state:
        return None, None
    vol, res = state["vol"], state["res"]
    k, row = int(k), int(row)
    axial = mask_overlay(vol.display[k], res.prob[k], TEAL, mask=res.mask[k])
    coronal = coronal_overlay(vol.display, res.mask, row, vol.spacing, axial_index=k)
    return axial, coronal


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
**Amber**: baseline, the same U-Net trained without synthetic MRI and GIN. The model expects axial T2 slices at liver
level in radiological orientation; other sequences or CT are out of scope.
"""

VOLUME_HELP = """
Upload a **NIfTI** file (`.nii`, `.nii.gz`) or a **zip of one DICOM series**. The scan is reoriented to radiological
view, each axial slice is segmented, and the result is cleaned in 3D (largest connected component, holes filled).
The liver volume is the voxel count times the voxel size. Use the sliders to move through the scan; the white line on
the coronal view marks the axial slice shown. Uploads are processed in memory and not stored.
"""

with gr.Blocks(title="Liver MRI segmentation") as demo:
    gr.Markdown(INTRO)
    with gr.Tabs():
        with gr.Tab("2D slice"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.File(label="MRI slice (PNG, JPG, DICOM)", type="filepath",
                                  file_types=[".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"])
                    compare = gr.Checkbox(value=True, label="Also show the baseline")
                    btn = gr.Button("Segment", variant="primary")
                    gr.Examples(examples=[[os.path.join(EX_DIR, e["image"]), True] for e in EXAMPLES],
                                example_labels=[e["label"] for e in EXAMPLES], inputs=[inp, compare],
                                label="AMOS examples (unseen hospitals)")
                with gr.Column(scale=2):
                    with gr.Row():
                        out_ours = gr.Image(label="Ours: predicted liver")
                        out_conf = gr.Image(label="Ours: confidence map")
                        out_base = gr.Image(label="Baseline: predicted liver")
                    info = gr.Markdown()
            gr.Markdown(HELP)
        with gr.Tab("3D volume"):
            vstate = gr.State(None, time_to_live=1800)  # free the volume after 30 min
            with gr.Row():
                with gr.Column(scale=1):
                    vinp = gr.File(label="Volume (.nii, .nii.gz, or .zip of a DICOM series)", type="filepath",
                                   file_types=[".nii", ".gz", ".zip"])
                    vmodel = gr.Radio(["ours", "baseline"], value="ours", label="Model")
                    vclean = gr.Checkbox(value=True, label="3D clean-up (largest component, fill holes)")
                    vbtn = gr.Button("Segment volume", variant="primary")
                    vinfo = gr.Markdown()
                    vfile = gr.File(label="Liver mask (NIfTI, same grid as the input)")
                with gr.Column(scale=2):
                    with gr.Row():
                        vax = gr.Image(label="Axial")
                        vcor = gr.Image(label="Coronal")
                    kslider = gr.Slider(0, 1, value=0, step=1, label="Axial slice (inferior → superior)")
                    rslider = gr.Slider(0, 1, value=0, step=1, label="Coronal plane (anterior → posterior)")
            gr.Markdown(VOLUME_HELP)

    outputs = [out_ours, out_conf, out_base, info]
    btn.click(run, [inp, compare], outputs)
    inp.change(lambda p, c: run(p, c) if p else (None, None, gr.update(), ""), [inp, compare], outputs)
    vbtn.click(run_volume, [vinp, vmodel, vclean], [vstate, kslider, rslider, vax, vcor, vfile, vinfo])
    kslider.change(_views, [vstate, kslider, rslider], [vax, vcor], show_progress="hidden")
    rslider.change(_views, [vstate, kslider, rslider], [vax, vcor], show_progress="hidden")

if __name__ == "__main__":
    demo.launch()
