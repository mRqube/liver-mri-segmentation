"""FastAPI service: endpoints, schemas, limits and error handling."""

import base64
import gzip
import io
import os

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.formparsers import MultiPartParser  # noqa: E402

from liverseg import api  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def _png(name="amos_0591_s044.png"):
    return open(os.path.join(EX, name), "rb").read()


def _nifti_bytes(shape=(64, 56, 6)):
    affine = np.diag([-1.5, -1.5, 5.0, 1.0])
    data = np.random.default_rng(0).normal(100, 10, shape).astype(np.float32)
    return gzip.compress(nib.Nifti1Image(data, affine).to_bytes()), data, affine


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and set(j["models"]) == {"ours", "baseline"}
    assert j["backend"] in ("onnxruntime", "pytorch")


def test_model_info(client):
    j = client.get("/model-info").json()
    assert j["threshold"] == 0.5 and "not a medical device" in j["disclaimer"].lower()
    assert j["licences"]["weights"].startswith("CC BY-NC-SA")
    if j["metrics"]:
        assert j["metrics"]["ours"]["dice"] == pytest.approx(0.913, abs=0.002)


def test_segment_png(client):
    r = client.post("/segment", files={"file": ("s.png", _png(), "image/png")}, params={"return_maps": True})
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    j = r.json()
    assert (j["width"], j["height"]) == (320, 260)
    assert 5 < j["liver_area_percent"] < 40 and j["flags"] == []
    mask = api.decode_png(j["mask_png"])
    assert mask.shape == (260, 320) and set(np.unique(mask)) <= {0, 255}
    assert api.decode_png(j["probability_png"]).shape == (260, 320)
    assert api.decode_png(j["uncertainty_png"]).shape == (260, 320)


def test_segment_flags_failure_case_and_baseline(client):
    j = client.post("/segment", files={"file": ("s.png", _png("amos_0544_s040.png"))}).json()
    assert "high_uncertainty" in [f["code"] for f in j["flags"]]
    j = client.post("/segment", files={"file": ("s.png", _png())},
                    params={"model": "baseline", "uncertainty": False, "return_mask": False}).json()
    assert j["model"] == "baseline" and j["uncertain_fraction"] is None and j["mask_png"] is None


def test_segment_input_errors_are_flagged(client):
    rgb = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    from PIL import Image

    Image.fromarray(rgb).save(buf, format="PNG")
    codes = [f["code"] for f in client.post("/segment", files={"file": ("c.png", buf.getvalue())}).json()["flags"]]
    assert "colour_image" in codes


@pytest.mark.parametrize("payload,status", [(b"not an image", 400), (b"", 400)])
def test_segment_bad_input(client, payload, status):
    assert client.post("/segment", files={"file": ("x.png", payload)}).status_code == status


def test_segment_rejects_unknown_model(client):
    assert client.post("/segment", files={"file": ("s.png", _png())}, params={"model": "x"}).status_code == 422


def test_segment_volume_json(client):
    raw, data, affine = _nifti_bytes()
    j = client.post("/segment-volume", files={"file": ("v.nii.gz", raw)}).json()
    assert j["shape"] == list(data.shape) and j["orientation"] == "LPS"
    assert j["spacing_mm"] == [5.0, 1.5, 1.5] and j["n_axial_slices"] == 6
    m = nib.Nifti1Image.from_bytes(gzip.decompress(base64.b64decode(j["mask_nifti_gz"])))
    assert m.shape == data.shape and np.allclose(m.affine, affine)
    assert j["liver_volume_ml"] == pytest.approx(np.asanyarray(m.dataobj).sum() * 1.5 * 1.5 * 5 / 1000, abs=0.01)


def test_segment_volume_nifti_and_uncertainty(client):
    raw, data, _ = _nifti_bytes()
    r = client.post("/segment-volume", files={"file": ("v.nii", gzip.decompress(raw))}, params={"format": "nifti"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/gzip"
    assert float(r.headers["x-liver-volume-ml"]) >= 0
    assert nib.Nifti1Image.from_bytes(gzip.decompress(r.content)).shape == data.shape
    j = client.post("/segment-volume", files={"file": ("v.nii.gz", raw)}, params={"uncertainty": True}).json()
    assert isinstance(j["slice_flags"], dict)


def test_segment_volume_bad_input(client):
    assert client.post("/segment-volume", files={"file": ("v.nii.gz", b"\x1f\x8bgarbage")}).status_code == 400
    assert client.post("/segment-volume", files={"file": ("v.txt", b"hello")}).status_code == 400


def test_size_limit_by_content_length(client, monkeypatch):
    monkeypatch.setitem(api.LIMITS, "/segment", 1000)
    r = client.post("/segment", files={"file": ("s.png", _png())})
    assert r.status_code == 413 and "limit" in r.json()["detail"]


def test_size_limit_while_streaming(client, monkeypatch):
    monkeypatch.setitem(api.LIMITS, "/segment", 1000)

    def chunks():  # a valid multipart body with no Content-Length header: the middleware has to count
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="s.png"\r\n\r\n'
        for _ in range(10):
            yield b"x" * 500
        yield b"\r\n--b--\r\n"

    r = client.post("/segment", content=chunks(), headers={"content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413


def test_uploads_stay_in_memory():
    assert MultiPartParser.spool_max_size > max(api.LIMITS.values())
