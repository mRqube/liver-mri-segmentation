"""The UI's two backends (in-process and HTTP API) give the same answers."""

import gzip
import os

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from liverseg import api  # noqa: E402
from liverseg.backends import ApiBackend, LocalBackend  # noqa: E402
from liverseg.inference import load_image_bytes  # noqa: E402
from liverseg.volume import load_volume_bytes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def backends():
    with TestClient(api.app) as c:
        yield LocalBackend(), ApiBackend("", client=c)


def test_slice_same_through_api(backends):
    local, remote = backends
    data = open(os.path.join(ROOT, "examples", "amos_0544_s040.png"), "rb").read()
    img = load_image_bytes(data)
    a = local.segment_slice(img, data, None, "ours", True)
    b = remote.segment_slice(img, data, None, "ours", True)
    assert (a.mask == b.mask).mean() > 0.9999  # identical up to fp32 noise at the 0.5 threshold
    assert np.abs(a.prob - b.prob).max() <= 1 / 255 + 1e-3  # probability is sent as an 8-bit PNG
    assert np.abs(a.std - b.std).max() <= 0.5 / 255 + 1e-3
    assert [f.code for f in a.flags] == [f.code for f in b.flags] == ["high_uncertainty"]
    c = remote.segment_slice(img, data, None, "baseline", False)
    assert c.std is None and c.uncertain_fraction is None


def test_volume_same_through_api(backends):
    local, remote = backends
    d = np.zeros((48, 40, 4), np.float32)
    for k in range(4):  # two copies of a real slice, stored in LPS voxel order
        d[:, :, k] = np.resize(load_image_bytes(open(os.path.join(ROOT, "examples", "amos_0517_s075.png"),
                                                     "rb").read()), (48, 40))
    data = gzip.compress(nib.Nifti1Image(d, np.diag([-2.0, -2.0, 4.0, 1.0])).to_bytes())
    vol = load_volume_bytes(data)
    a = local.segment_volume(vol, data, "ours", True, True)
    b = remote.segment_volume(vol, data, "ours", True, True)
    assert a.mask.shape == b.mask.shape == vol.display.shape
    assert (a.mask == b.mask).mean() > 0.999
    assert b.volume_ml == pytest.approx(a.volume_ml, rel=0.01)
    assert b.possibly_flipped == a.possibly_flipped
    assert set(b.slice_flags) == set(a.slice_flags)


def test_api_errors_surface_as_runtime_error(backends):
    _, remote = backends
    with pytest.raises(RuntimeError, match="400"):
        remote.segment_slice(None, b"not an image", None, "ours", False)
