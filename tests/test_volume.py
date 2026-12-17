"""3D pipeline: orientation handling, DICOM stacking, post-processing and volumetry."""

import io
import os
import zipfile

import nibabel as nib
import numpy as np
import pytest
from nibabel.orientations import apply_orientation, axcodes2ornt, inv_ornt_aff, ornt_transform

from liverseg.inference import load_model, predict
from liverseg.volume import (
    Volume,
    from_display,
    load_volume,
    mask_volume_ml,
    postprocess,
    predict_slices,
    save_mask_nifti,
    segment_volume,
    to_display,
)

RAS_AFFINE = np.diag([0.9, 1.1, 3.0, 1.0])


@pytest.fixture(scope="module")
def net():
    return load_model("ours")


def _reoriented(data_ras, codes):
    """The same image stored in another voxel order, with the matching affine."""
    t = ornt_transform(axcodes2ornt("RAS"), axcodes2ornt(codes))
    return apply_orientation(data_ras, t), RAS_AFFINE @ inv_ornt_aff(t, data_ras.shape)


@pytest.mark.parametrize("codes", ["RAS", "LPS", "LAS", "PIL", "ASR", "SRA"])
def test_orientation_round_trip(codes):
    a = np.arange(7 * 5 * 4, dtype=np.float32).reshape(7, 5, 4)
    data, affine = _reoriented(a, codes)
    assert nib.aff2axcodes(affine) == tuple(codes)
    np.testing.assert_array_equal(to_display(data, affine), to_display(a, RAS_AFFINE))
    np.testing.assert_array_equal(from_display(to_display(data, affine), affine), data)


def test_display_is_radiological():
    a = np.zeros((10, 8, 6), np.float32)  # RAS: i left->right, j posterior->anterior, k inferior->superior
    a[9, 4, 2] = 1  # patient's far right
    a[3, 7, 2] = 2  # most anterior
    a[3, 4, 5] = 3  # most superior
    d = to_display(a, RAS_AFFINE)
    assert d.shape == (6, 8, 10)
    assert d[2, :, 0].max() == 1  # patient right is the image's left column
    assert d[2, 0, :].max() == 2  # anterior is the top row
    assert d[5].max() == 3  # superior is the last slice


def _dicom_series_zip(slices, z_positions, spacing=(0.8, 0.7)):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    series_uid, buf = generate_uid(), io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, (px, zpos) in enumerate(zip(slices, z_positions, strict=True)):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(f"{i}.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
            ds.Modality, ds.SeriesInstanceUID = "MR", series_uid
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]  # standard axial
            ds.ImagePositionPatient = [-100.0, -80.0, float(zpos)]
            ds.PixelSpacing = list(spacing)
            ds.Rows, ds.Columns = px.shape
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
            ds.PixelData = px.astype(np.uint16).tobytes()
            f = io.BytesIO()
            ds.save_as(f, enforce_file_format=True)
            z.writestr(f"series/IMG{i:03d}.dcm", f.getvalue())
        z.writestr("series/readme.txt", "not a dicom file")
    return buf.getvalue()


def test_dicom_series_zip(tmp_path):
    rng = np.random.default_rng(0)
    slices = [rng.integers(0, 1000, (12, 10)).astype(np.uint16) for _ in range(5)]
    z = [40.0, 0.0, 20.0, 10.0, 30.0]  # files arrive out of order
    p = tmp_path / "series.zip"
    p.write_bytes(_dicom_series_zip(slices, z))
    vol = load_volume(str(p))
    order = np.argsort(z)  # display goes inferior -> superior
    assert vol.display.shape == (5, 12, 10)
    for k, idx in enumerate(order):  # standard axial DICOM rows/cols are already radiological
        np.testing.assert_array_equal(vol.display[k], slices[idx])
    assert vol.spacing == pytest.approx((10.0, 0.8, 0.7))
    assert vol.axcodes == ("L", "P", "S")


def test_zip_without_dicom(tmp_path):
    p = tmp_path / "junk.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("a.txt", "hello")
    with pytest.raises(ValueError):
        load_volume(str(p))


def test_unsupported_format(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError):
        load_volume(str(p))


def test_sphere_volume():
    sz, sy, sx, r = 2.5, 0.8, 0.8, 40.0
    zz, yy, xx = np.ogrid[-60:60:sz, -60:60:sy, -60:60:sx]
    sphere = (zz**2 + yy**2 + xx**2) <= r**2
    expected = 4 / 3 * np.pi * r**3 / 1000  # 268.08 mL
    assert mask_volume_ml(sphere, (sz, sy, sx)) == pytest.approx(expected, rel=0.01)


def test_sphere_volume_through_nifti(tmp_path):
    """A sphere written as NIfTI in LPS order keeps its volume after loading and saving."""
    sp, r = (0.9, 1.1, 3.0), 30.0
    xx, yy, zz = np.meshgrid(*[np.arange(-45, 45, s) for s in sp], indexing="ij")
    sphere = ((xx**2 + yy**2 + zz**2) <= r**2).astype(np.uint8)
    data, affine = sphere[::-1, ::-1, :], np.diag([-sp[0], -sp[1], sp[2], 1.0])  # stored in LPS voxel order
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "s.nii.gz")
    vol = load_volume(str(tmp_path / "s.nii.gz"))
    assert vol.spacing == pytest.approx((sp[2], sp[1], sp[0]))
    ml = mask_volume_ml(vol.display > 0.5, vol.spacing)
    assert ml == pytest.approx(4 / 3 * np.pi * r**3 / 1000, rel=0.02)
    out = save_mask_nifti(vol.display > 0.5, vol, str(tmp_path / "m.nii.gz"))
    back = nib.load(out)
    np.testing.assert_array_equal(np.asanyarray(back.dataobj), data)
    np.testing.assert_allclose(back.affine, affine)


def test_postprocess_keeps_largest_and_fills_holes():
    m = np.zeros((10, 30, 30), bool)
    m[2:8, 5:20, 5:20] = True
    m[4:6, 10:14, 10:14] = False  # enclosed hole
    m[3, 25:28, 25:28] = True  # small separate blob
    out = postprocess(m)
    assert not out[3, 25:28, 25:28].any()
    assert out[4:6, 10:14, 10:14].all()
    assert out.sum() == 6 * 15 * 15
    assert not postprocess(np.zeros((3, 4, 4), bool)).any()


def test_predict_slices_matches_2d(net):
    rng = np.random.default_rng(1)
    slices = rng.random((5, 90, 70)).astype(np.float32) * 400
    batched = predict_slices(net, slices, batch_size=2)
    for k in range(5):
        np.testing.assert_allclose(batched[k], predict(net, slices[k]).prob, atol=1e-5)


def test_segment_synthetic_volume(net, tmp_path):
    rng = np.random.default_rng(2)
    data = rng.normal(100, 10, (64, 56, 12)).astype(np.float32)
    affine = np.diag([-1.5, -1.5, 5.0, 1.0])
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "v.nii.gz")
    vol = load_volume(str(tmp_path / "v.nii.gz"))
    res = segment_volume(net, vol, batch_size=4)
    assert res.prob.shape == res.mask.shape == (12, 56, 64)
    assert 0 <= res.prob.min() and res.prob.max() <= 1
    assert res.volume_ml == pytest.approx(res.mask.sum() * 1.5 * 1.5 * 5.0 / 1000)
    out = nib.load(save_mask_nifti(res.mask, vol, str(tmp_path / "mask.nii.gz")))
    assert out.shape == data.shape
    np.testing.assert_allclose(out.affine, affine)
    assert set(np.unique(np.asanyarray(out.dataobj))) <= {0, 1}


def _pseudo_volume(flip=False):
    """Two real AMOS slices of the same size stacked into a tiny volume (enough for the 3D code paths)."""
    from liverseg.inference import load_image

    ex = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    sl = [load_image(os.path.join(ex, f"{n}.png")) for n in ("amos_0591_s044", "amos_0547_s048")]
    d = np.stack(sl).astype(np.float32)
    if flip:
        d = np.ascontiguousarray(d[:, :, ::-1])
    return Volume(display=d, affine=np.diag([-1.0, -1.0, 3.0, 1.0]), shape=d.shape[::-1], spacing=(3.0, 1.0, 1.0))


def test_orientation_check_detects_flip(net):
    ok = segment_volume(net, _pseudo_volume())
    flipped = segment_volume(net, _pseudo_volume(flip=True))
    assert ok.mirror_ratio < 1.0 and not ok.possibly_flipped
    assert flipped.possibly_flipped


def test_volume_uncertainty(net):
    res = segment_volume(net, _pseudo_volume(), uncertainty=True)
    assert res.var is not None and res.var.shape == res.prob.shape and res.var.min() >= 0
    assert set(res.slice_flags) <= set(res.slices_with_liver)
    assert segment_volume(net, _pseudo_volume(), check_orientation=False).mirror_ratio != 0  # nan when skipped
