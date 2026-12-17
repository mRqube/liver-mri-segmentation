"""Overlays, and the Gradio app's functions (without launching a server)."""

import gzip
import os

import nibabel as nib
import numpy as np
import pytest

from liverseg.inference import load_image
from liverseg.quality import Flag
from liverseg.visualize import (
    AMBER,
    TEAL,
    confidence_overlay,
    coronal_overlay,
    mask_overlay,
    to_rgb,
    uncertainty_overlay,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")


@pytest.fixture(scope="module")
def img():
    return load_image(os.path.join(EX, "amos_0591_s044.png"))


def test_to_rgb(img):
    rgb = to_rgb(img)
    assert rgb.shape == (*img.shape, 3) and rgb.min() >= 0 and rgb.max() <= 255


def test_mask_overlay(img):
    prob = np.zeros(img.shape, np.float32)
    prob[100:150, 60:120] = 0.9
    out = mask_overlay(img, prob, TEAL, ground_truth=prob > 0.5, size=320)
    assert out.dtype == np.uint8 and out.shape == (260, 320, 3)
    inside = out[125, 90].astype(int)
    assert inside[1] > inside[0]  # teal tint inside the mask
    out2 = mask_overlay(img, None, AMBER, mask=prob > 0.5, size=320)
    assert out2.shape == out.shape


def test_confidence_and_uncertainty_overlays(img):
    prob = np.linspace(0, 1, img.size, dtype=np.float32).reshape(img.shape)
    assert confidence_overlay(img, prob, size=200).shape[1:] == (200, 3)
    assert uncertainty_overlay(img, prob * 0.4, size=200).dtype == np.uint8


def test_coronal_overlay_keeps_proportions():
    vol = np.random.default_rng(0).random((10, 40, 50)).astype(np.float32)
    mask = np.zeros(vol.shape, bool)
    mask[3:7, 20, 10:30] = True
    out = coronal_overlay(vol, mask, row=20, spacing=(5.0, 1.0, 1.0), axial_index=4, size=200)
    assert out.shape == (200, 200, 3)  # 10 slices x 5 mm = 50 mm tall, 50 columns x 1 mm = 50 mm wide
    assert (out == 255).all(axis=2).any()  # the white axial-level line


# ----------------------------------------------------------------------------- the Gradio app


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("gradio")
    os.environ.pop("LIVERSEG_API_URL", None)
    import app as app_module

    return app_module


def test_app_2d_example(app):
    ours, conf, unc, base, banner, text = app.run(os.path.join(EX, "amos_0544_s040.png"), True)
    assert ours.shape == conf.shape == unc.shape and ours.dtype == np.uint8
    assert "High uncertainty" in banner and "Dice" in text and "baseline" in text
    _, _, _, base, banner, _ = app.run(os.path.join(EX, "amos_0591_s044.png"), False)
    assert "No quality issues" in banner


def test_app_2d_errors(app, tmp_path):
    import gradio as gr

    with pytest.raises(gr.Error):
        app.run(None, True)
    tiny = tmp_path / "tiny.png"
    from PIL import Image

    Image.fromarray(np.zeros((8, 8), np.uint8)).save(tiny)
    with pytest.raises(gr.Error):
        app.run(str(tiny), True)


def test_app_volume(app, tmp_path):
    d = np.stack([load_image(os.path.join(EX, n)) for n in ("amos_0591_s044.png", "amos_0547_s048.png")], -1)
    p = tmp_path / "v.nii.gz"
    p.write_bytes(
        gzip.compress(
            nib.Nifti1Image(d.transpose(1, 0, 2)[::-1, ::-1].copy(), np.diag([-1.0, -1.0, 3.0, 1.0])).to_bytes()
        )
    )
    out = app.run_volume(str(p), "ours", True, True)
    state, kslider, rslider, ax, cor, unc, note, mask_file, banners, text = out
    assert "Liver volume" in text and os.path.exists(mask_file)
    assert ax.dtype == np.uint8 and cor.dtype == np.uint8 and unc is not None
    assert app._views(None, 0, 0) == (None, None, None, "")
    a2 = app._views(state, 0, 10)
    assert a2[0].shape == ax.shape


def test_app_volume_errors(app, tmp_path):
    import gradio as gr

    with pytest.raises(gr.Error):
        app.run_volume(None, "ours", True, False)
    bad = tmp_path / "bad.nii.gz"
    bad.write_bytes(b"not a volume")
    with pytest.raises(gr.Error):
        app.run_volume(str(bad), "ours", True, False)


def test_flags_html_and_rgb(app, tmp_path):
    html = app.flags_html([Flag("x", "error", "<b>bad</b>"), Flag("y", "warning", "careful")])
    assert "Input looks out of range" in html and "&lt;b&gt;" in html and "careful" in html
    assert "No quality issues" in app.flags_html([])
    from PIL import Image

    p = tmp_path / "c.png"
    Image.fromarray(np.zeros((40, 40, 3), np.uint8)).save(p)
    assert app._rgb(str(p)).shape == (40, 40, 3)
    assert app._rgb(os.path.join(EX, "amos_0591_s044.png")) is None
