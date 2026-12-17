"""TTA uncertainty, quality flags and calibration metrics."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from liverseg.inference import load_image, load_model, predict, preprocess
from liverseg.metrics import Reliability, roc_auc
from liverseg.quality import assess, check_input, check_prediction, colourfulness
from liverseg.uncertainty import TTAResult, _augment, _unwarp, tta_predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
EXAMPLES = {e["image"]: e for e in json.load(open(os.path.join(EX, "examples.json")))}


@pytest.fixture(scope="module")
def net():
    return load_model("ours")


def _img(name):
    return load_image(os.path.join(EX, name))


def test_tta_keeps_single_pass_prediction(net):
    img = _img("amos_0591_s044.png")
    r = tta_predict(net, img)
    np.testing.assert_allclose(r.prob, predict(net, img).prob, atol=1e-5)
    assert r.mean.shape == r.var.shape == img.shape
    assert r.var.min() >= 0 and 0 <= r.mean.min() and r.mean.max() <= 1


def test_identity_only_tta_has_zero_variance(net):
    img = _img("amos_0517_s075.png")
    r = tta_predict(net, img, transforms=((1.0, 1.0, 0.0),) * 3)
    assert r.var.max() < 1e-10
    np.testing.assert_allclose(r.mean, r.prob, atol=1e-6)


@pytest.mark.parametrize("zoom", [0.92, 1.08])
def test_zoom_is_undone(zoom):
    x = preprocess(_img("amos_0517_s075.png"))
    xa, m = _augment(x, 1.0, zoom, 0.0, seed=0)
    back, valid = _unwarp((xa + 1) / 2, m)
    v = valid > 0
    inner = np.zeros_like(v)
    inner[8:-8, 8:-8] = True  # interpolation at the crop edge is not exact
    assert np.abs(back - (x + 1) / 2)[v & inner].mean() < 0.02


def test_gamma_keeps_range():
    x = preprocess(np.random.default_rng(0).random((64, 64)).astype(np.float32))
    for g in (0.8, 1.25):
        xa, _ = _augment(x, g, 1.0, 0.0, seed=0)
        assert -1.0001 <= xa.min() and xa.max() <= 1.0001


@pytest.mark.parametrize(
    "name,flagged",
    [
        ("amos_0544_s040.png", True),
        ("amos_0556_s038.png", True),  # the two known failure cases
        ("amos_0517_s075.png", False),
        ("amos_0591_s044.png", False),
    ],
)
def test_uncertainty_flags_on_examples(net, name, flagged):
    img = _img(name)
    codes = [f.code for f in assess(img, tta_predict(net, img))]
    assert ("high_uncertainty" in codes) == flagged
    assert not any(f.level == "error" for f in check_input(img))


def test_mirrored_slice_is_flagged(net):
    img = np.ascontiguousarray(_img("amos_0591_s044.png")[:, ::-1])  # liver on the wrong side
    assert "high_uncertainty" in [f.code for f in assess(img, tta_predict(net, img))]


def test_empty_mask_flag():
    z = np.zeros((64, 64), np.float32)
    assert [f.code for f in check_prediction(TTAResult(z, z, z))] == ["empty_mask"]


def test_uncertain_fraction_bounds():
    p = np.zeros((10, 10), np.float32)
    p[:5] = 0.9
    var = np.zeros_like(p)
    assert TTAResult(p, p, var).uncertain_fraction() == 0.0
    var[:5, :1] = 0.04  # std 0.2 on 5 of the 50 liver pixels
    assert TTAResult(p, p, var).uncertain_fraction() == pytest.approx(0.1)
    mid = np.full_like(p, 0.5)
    assert TTAResult(p, mid, var).uncertain_fraction() == 1.0


def _codes(img, rgb=None):
    return {f.code for f in check_input(img, rgb)}


def test_input_checks_catch_bad_inputs():
    good = _img("amos_0517_s075.png")
    rng = np.random.default_rng(0)
    assert _codes(good) == set()
    assert "blank" in _codes(np.full((64, 64), 5.0))
    assert "too_small" in _codes(np.zeros((16, 16)))
    gt = np.array(Image.open(os.path.join(EX, "amos_0517_s075_gt.png")).convert("L"), np.float32)
    assert "few_values" in _codes(gt)
    assert "too_bright" in _codes(255 - good)  # inverted contrast
    assert _codes(rng.random((200, 200)) * 255) & {"no_background", "noisy"}
    assert "no_structure" in _codes(np.tile(np.linspace(0, 255, 200), (200, 1)))


def test_colour_check():
    rng = np.random.default_rng(0)
    colour = rng.integers(0, 255, (100, 100, 3)).astype(np.uint8)
    grey = np.repeat(rng.integers(0, 255, (100, 100, 1)), 3, 2).astype(np.uint8)
    assert colourfulness(grey) == pytest.approx(0, abs=1e-6)
    assert "colour_image" in _codes(colour.mean(2), colour)
    assert "colour_image" not in _codes(grey[..., 0].astype(np.float32), grey)


def test_reliability_perfectly_calibrated():
    rng = np.random.default_rng(0)
    p = rng.random(400_000)
    r = Reliability()
    r.add(p, rng.random(p.size) < p)
    assert r.ece < 0.005
    assert r.brier == pytest.approx(1 / 6, abs=0.005)  # E[p(1-p)] for uniform p


def test_reliability_overconfident():
    r = Reliability()
    t = np.zeros(1000, bool)
    t[::2] = True
    r.add(np.full(1000, 0.9), t)
    assert r.ece == pytest.approx(0.4)
    r2 = Reliability()
    r2.add(np.full(10, 0.9), np.ones(10), where=np.arange(10) < 5)
    assert r2.n == 5


def test_roc_auc():
    assert roc_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert roc_auc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert roc_auc([0.5, 0.5], [1, 0]) == 0.5
    rng = np.random.default_rng(1)
    s, y = rng.random(60), rng.random(60) < 0.4
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert roc_auc(s, y) == pytest.approx(brute)
    assert np.isnan(roc_auc([0.1, 0.2], [0, 0]))
