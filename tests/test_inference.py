"""Smoke and regression tests: the models load, shapes are right, and the bundled examples keep their Dice."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from liverseg.inference import dice, load_image, load_model, predict, preprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
EXAMPLES = json.load(open(os.path.join(EX, "examples.json")))

# Dice of each bundled example, measured when the weights were exported (ours, baseline)
EXPECTED = {
    "amos_0591_s044.png": (0.961, 0.001),
    "amos_0547_s048.png": (0.961, 0.185),
    "amos_0572_s038.png": (0.940, 0.492),
    "amos_0517_s075.png": (0.968, 0.963),
    "amos_0544_s040.png": (0.332, 0.097),
    "amos_0556_s038.png": (0.705, 0.830),
}


@pytest.fixture(scope="module")
def nets():
    return {k: load_model(k) for k in ("ours", "baseline")}


def test_preprocess_range_and_shape():
    x = preprocess(np.random.rand(300, 260).astype(np.float32) * 900)
    assert x.shape == (128, 128)
    assert -1.0001 <= x.min() and x.max() <= 1.0001


def test_prediction_matches_input_size(nets):
    img = np.random.rand(290, 320).astype(np.float32)
    pred = predict(nets["ours"], img)
    assert pred.prob.shape == img.shape
    assert 0.0 <= pred.prob.min() and pred.prob.max() <= 1.0


def test_unknown_model_name():
    with pytest.raises(ValueError):
        load_model("nope")


@pytest.mark.parametrize("ex", EXAMPLES, ids=[e["image"] for e in EXAMPLES])
def test_example_dice_unchanged(nets, ex):
    img = load_image(os.path.join(EX, ex["image"]))
    gt = np.array(Image.open(os.path.join(EX, ex["mask"])).convert("L")) > 127
    want_ours, want_base = EXPECTED[ex["image"]]
    assert dice(predict(nets["ours"], img).mask, gt) == pytest.approx(want_ours, abs=0.01)
    assert dice(predict(nets["baseline"], img).mask, gt) == pytest.approx(want_base, abs=0.01)
