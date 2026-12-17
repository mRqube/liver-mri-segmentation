"""Gradio web app: upload an MRI slice, get the liver mask, a confidence map and a baseline comparison."""
import hashlib
import json
import os

import gradio as gr
import numpy as np
import torch
from PIL import Image

from liverseg.inference import dice, load_image, load_model, predict
from liverseg.visualize import AMBER, TEAL, confidence_overlay, mask_overlay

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


INTRO = """
# Liver segmentation on MRI with very few labels
A 2D U-Net that segments the liver on **abdominal MRI** while trained mostly on **CT**, plus only **30 labelled MRI
patients** and diffusion-generated synthetic MRI. Upload an **axial T2-weighted MRI slice** (PNG, JPG or DICOM) or click
an example. The examples are from **AMOS22**, hospitals the model never saw in training.

⚠️ *Research and portfolio demo. Not a medical device; do not use for diagnosis or treatment.*
"""

HELP = """
**Teal**: our prediction · **Confidence map**: yellow = sure it is liver, light-blue line = uncertain band (0.2–0.8) ·
**Amber**: baseline, the same U-Net trained without synthetic MRI and GIN. The model expects axial T2 slices at liver
level in radiological orientation; other sequences or CT are out of scope.
"""

with gr.Blocks(title="Liver MRI segmentation") as demo:
    gr.Markdown(INTRO)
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
    outputs = [out_ours, out_conf, out_base, info]
    btn.click(run, [inp, compare], outputs)
    inp.change(lambda p, c: run(p, c) if p else (None, None, gr.update(), ""), [inp, compare], outputs)

if __name__ == "__main__":
    demo.launch()
