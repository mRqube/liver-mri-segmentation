"""Command-line scripts, run end to end on small fake data built from the bundled examples."""

import gzip
import json
import os

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
EXAMPLES = json.load(open(os.path.join(EX, "examples.json")))


def _slices():
    return [np.array(Image.open(os.path.join(EX, e["image"])).convert("L"), np.float32) for e in EXAMPLES]


@pytest.fixture(scope="module")
def fake_amos(tmp_path_factory):
    d = tmp_path_factory.mktemp("amos")
    for i, (e, img) in enumerate(zip(EXAMPLES, _slices(), strict=True)):
        seg = (np.array(Image.open(os.path.join(EX, e["mask"])).convert("L")) > 127).astype(np.uint8)
        np.savez(d / f"amos_{9000 + i // 3:04d}_s{i:03d}.npz", mri=img, seg=seg)
    return d


@pytest.fixture(scope="module")
def slice_stack(tmp_path_factory):
    p = tmp_path_factory.mktemp("stack") / "slices.npz"
    import cv2

    same = [cv2.resize(s, (256, 256)) for s in _slices()]  # the examples differ in size
    np.savez(p, mri=np.stack(same).astype(np.float16), more=np.stack(same[:2]).astype(np.float16))
    return p


@pytest.fixture(scope="module")
def nifti(tmp_path_factory):
    d = np.stack(_slices()[:2], -1).transpose(1, 0, 2)[::-1, ::-1].copy()  # LPS voxel order
    p = tmp_path_factory.mktemp("vol") / "scan.nii.gz"
    p.write_bytes(gzip.compress(nib.Nifti1Image(d, np.diag([-1.0, -1.0, 3.0, 1.0])).to_bytes()))
    return p


def test_predict_folder(tmp_path, capsys):
    import predict

    predict.main([EX, "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert out.count("liver") == 6  # the *_gt.png masks are skipped
    for e in EXAMPLES:
        stem = e["image"][:-4]
        for suffix in ("_mask", "_overlay", "_confidence"):
            assert (tmp_path / f"{stem}{suffix}.png").exists()
    predict.main([os.path.join(EX, "amos_0591_s044.png"), "--out", str(tmp_path / "one"), "--model", "baseline"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        predict.main([str(empty)])


def test_segment_volume_cli(nifti, tmp_path, capsys):
    import segment_volume

    segment_volume.main([str(nifti), "--out", str(tmp_path), "--json"])
    j = json.loads(capsys.readouterr().out)
    assert j["orientation"] == "LPS" and j["slices"] == 2 and os.path.exists(j["mask"])
    assert nib.load(j["mask"]).shape == nib.load(str(nifti)).shape
    segment_volume.main([str(nifti), "--out", str(tmp_path), "--no-clean", "--model", "baseline"])
    assert "liver volume" in capsys.readouterr().out
    assert segment_volume._stem("/a/b/scan.nii") == "scan" and segment_volume._stem("/a/dicom/") == "dicom"


def test_fit_uncertainty_threshold(slice_stack, capsys):
    import fit_uncertainty_threshold

    fit_uncertainty_threshold.main([str(slice_stack), "--key", "mri", "--quantile", "0.5"])
    out = capsys.readouterr().out
    assert "threshold at q=0.5" in out and "slices with liver out of 6" in out


def test_evaluate_uncertainty(fake_amos, slice_stack, tmp_path, capsys):
    import evaluate_uncertainty

    evaluate_uncertainty.main(["--amos", str(fake_amos), "--out", str(tmp_path), "--flag-sets", str(slice_stack)])
    j = json.load(open(tmp_path / "uncertainty_amos.json"))
    assert j["ours"]["slices"] == 6 and 0 <= j["ours"]["any_flag_rate"] <= 1
    assert set(j["flag_rates_other_inputs"]) == {"mri", "more"}
    assert (tmp_path / "reliability.png").exists()
    with pytest.raises(SystemExit):
        evaluate_uncertainty.main(["--amos", str(tmp_path / "nothing")])


def test_export_onnx(slice_stack, tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    import export_onnx

    export_onnx.main(["--out", str(tmp_path), "--dynamic-int8", "--calibration", str(slice_stack), "--n-calib", "4"])
    out = capsys.readouterr().out
    for m in ("ours", "baseline"):
        for suffix in ("", ".int8", ".int8dyn"):
            assert (tmp_path / f"{m}{suffix}.onnx").exists()
    assert "max |p_onnx - p_torch|" in out


def test_latency_helpers(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    import benchmark_latency as bl

    r = bl.run_one("pytorch-fp32", None, repeats=1)
    assert {"batch1_ms", "tta_256px_ms", "volume_40x256x256_s"} <= set(r)
    assert all(v > 0 for v in r.values())
    a = bl.api_latency(repeats=1)
    assert a["api_segment_ms"] > 0
    res = {"pytorch-fp32": {**r, "size_mb": 19.6, "amos_dice": 0.91}, "onnx-int8-dynamic": {"error": "not built"}}
    bl.write_markdown(res, {"cpu": bl._cpu_name(), "cores": 2, "python": "3", "api": a}, str(tmp_path / "l.md"))
    md = (tmp_path / "l.md").read_text()
    assert "pytorch-fp32" in md and "not available" in md and "API end to end" in md
