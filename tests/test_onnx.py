"""ONNX export and the onnxruntime backend agree with PyTorch."""

import json
import os

import numpy as np
import pytest
from PIL import Image

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from liverseg.inference import dice, forward_probs, load_image, load_model, predict, preprocess  # noqa: E402
from liverseg.onnx_backend import OnnxModel, export_onnx, load_onnx_model, onnx_path  # noqa: E402
from liverseg.volume import Volume, segment_volume  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
EXAMPLES = json.load(open(os.path.join(EX, "examples.json")))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx")
    return {m: OnnxModel(export_onnx(m, str(d / f"{m}.onnx"))) for m in ("ours", "baseline")}


def _batch():
    return np.stack([preprocess(load_image(os.path.join(EX, e["image"]))) for e in EXAMPLES])


@pytest.mark.parametrize("name", ["ours", "baseline"])
def test_fp32_onnx_matches_pytorch(exported, name):
    """fp32 ONNX vs PyTorch on the six AMOS examples.

    The mean difference must be below 1e-5 and the maximum below 1e-3, and masks may differ only at pixels whose
    probability is within 1e-3 of the 0.5 threshold. The maximum is bounded at 1e-3, not 1e-4: on real slices
    a few pixels differ by up to ~8e-4 because PyTorch's own fp32 CPU kernels deviate from a float64 reference
    by up to ~9e-4, while onnxruntime stays closer to it (see README).
    """
    x = _batch()
    p_t = forward_probs(load_model(name), x)
    p_o = forward_probs(exported[name], x)
    d = np.abs(p_o - p_t)
    assert d.mean() < 1e-5
    assert d.max() < 1e-3
    flipped = (p_o > 0.5) != (p_t > 0.5)
    assert np.all(np.abs(p_t[flipped] - 0.5) < 1e-3)  # only pixels sitting on the threshold
    assert flipped.mean() < 1e-4


def test_dynamic_batch(exported):
    x = _batch()
    one = np.concatenate([forward_probs(exported["ours"], x[i : i + 1]) for i in range(len(x))])
    np.testing.assert_allclose(forward_probs(exported["ours"], x), one, atol=1e-5)


def test_onnx_backend_in_2d_and_3d_paths(exported):
    net = exported["ours"]
    img = load_image(os.path.join(EX, "amos_0591_s044.png"))
    np.testing.assert_allclose(predict(net, img).prob, predict(load_model("ours"), img).prob, atol=1e-3)
    d = np.stack([img, img]).astype(np.float32)
    vol = Volume(display=d, affine=np.diag([-1.0, -1.0, 3.0, 1.0]), shape=d.shape[::-1], spacing=(3.0, 1.0, 1.0))
    res = segment_volume(net, vol, uncertainty=True)
    assert res.mask.shape == d.shape and res.volume_ml > 0 and not res.possibly_flipped


@pytest.mark.skipif(not os.path.exists(onnx_path("ours", "int8")), reason="static INT8 model not present")
def test_committed_int8_models():
    gt = {e["image"]: np.array(Image.open(os.path.join(EX, e["mask"])).convert("L")) > 127 for e in EXAMPLES}
    ours_t, ours_q = load_model("ours"), load_onnx_model("ours", "int8")
    for e in EXAMPLES:  # measured: within 0.021 of fp32 on every example
        img = load_image(os.path.join(EX, e["image"]))
        d_t = dice(predict(ours_t, img).mask, gt[e["image"]])
        assert dice(predict(ours_q, img).mask, gt[e["image"]]) == pytest.approx(d_t, abs=0.03)
    img = load_image(os.path.join(EX, "amos_0517_s075.png"))  # the baseline's well-segmented example
    assert dice(predict(load_onnx_model("baseline", "int8"), img).mask, gt["amos_0517_s075.png"]) > 0.95


def test_onnx_path_validation():
    with pytest.raises(ValueError):
        onnx_path("nope")
    with pytest.raises(ValueError):
        onnx_path("ours", "fp16")
    with pytest.raises(FileNotFoundError):
        load_onnx_model("ours", folder="/nonexistent")
