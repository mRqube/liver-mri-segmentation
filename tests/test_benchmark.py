"""Per-patient metrics, statistics and the benchmark script, on synthetic data and the bundled examples."""

import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

from liverseg.metrics import bootstrap_ci, paired_test, pooled_dice, surface_distances

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _disc(r, size=128, c=(64, 64)):
    yy, xx = np.mgrid[:size, :size]
    return (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r**2


def test_pooled_dice_pools_slices():
    p = np.zeros((3, 8, 8), bool)
    g = np.zeros((3, 8, 8), bool)
    p[0, :4] = g[0, :4] = True  # patient 0, perfect slice: 32 px
    g[1, :2] = True  # patient 0, missed slice: 16 px
    p[2, :1] = True  # patient 1, no ground truth at all
    d = pooled_dice(p, g, np.array([0, 0, 1]))
    assert d[0] == pytest.approx(2 * 32 / (32 + 48))  # pooled, not the mean of slice Dice (0.5)
    assert np.isnan(d[1])


def test_surface_distances_concentric_discs():
    p, g = _disc(20)[None], _disc(23)[None]
    hd, asd = surface_distances(p, g, np.array([0]))
    assert hd[0] == pytest.approx(3, abs=1)
    assert asd[0] == pytest.approx(3, abs=0.6)
    hd0, asd0 = surface_distances(g, g, np.array([0]))
    assert hd0[0] == 0 and asd0[0] == 0


def test_surface_distances_worst_case_and_skips():
    empty = np.zeros((1, 128, 128), bool)
    hd, asd = surface_distances(empty, _disc(10)[None], np.array([0]))
    assert hd[0] == pytest.approx(np.hypot(128, 128))
    assert asd[0] == pytest.approx(np.hypot(128, 128))
    hd, _ = surface_distances(empty, empty, np.array([0]))
    assert np.isnan(hd[0])  # neither has liver: skipped, no distance for the patient


def test_bootstrap_ci():
    x = np.random.default_rng(0).normal(0.9, 0.05, 40)
    m, lo, hi = bootstrap_ci(x, 4000)
    assert lo < m < hi and m == pytest.approx(x.mean())
    assert hi - lo == pytest.approx(2 * 1.96 * x.std(ddof=1) / np.sqrt(40), rel=0.2)
    assert bootstrap_ci(x, 500, seed=3) == bootstrap_ci(x, 500, seed=3)


def test_paired_test():
    rng = np.random.default_rng(1)
    a = rng.normal(0.8, 0.05, 30)
    t = paired_test(a, a + 0.05 + rng.normal(0, 0.01, 30), 2000)
    assert t["mean_diff"] == pytest.approx(0.05, abs=0.01)
    assert t["ci_low"] > 0 and t["wilcoxon_p"] < 1e-4 and t["b_better"] == 30
    assert np.isnan(paired_test(a, a, 100)["wilcoxon_p"])


@pytest.fixture(scope="module")
def fake_amos(tmp_path_factory):
    """Two 'patients' made of the bundled AMOS example slices, in the benchmark's npz format."""
    d = tmp_path_factory.mktemp("amos")
    ex = json.load(open(os.path.join(ROOT, "examples", "examples.json")))
    for i, e in enumerate(ex):
        img = np.array(Image.open(os.path.join(ROOT, "examples", e["image"])).convert("L"), np.float32)
        seg = (np.array(Image.open(os.path.join(ROOT, "examples", e["mask"])).convert("L")) > 127).astype(np.uint8)
        np.savez(d / f"amos_{9000 + i // 3:04d}_s{i:03d}.npz", mri=img, seg=seg)
    return d


def test_benchmark_end_to_end(fake_amos, tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import benchmark

    out = tmp_path / "docs"
    s = benchmark.main(["--amos", str(fake_amos), "--out", str(out), "--n-boot", "200"])
    for f in ("benchmark.md", "benchmark.json", "benchmark_dice.png", "benchmark_surface.png", "reliability.png"):
        assert (out / f).exists(), f
    assert s["ours"]["dice"]["mean"] > s["baseline"]["dice"]["mean"]  # true on these six examples
    j = json.load(open(out / "benchmark.json"))
    assert j["patients"] == 2 and j["slices"] == 6
    assert set(j["per_patient"]["ours"]["dice"]) == {"amos_9000", "amos_9001"}
    with pytest.raises(SystemExit):  # six hand-picked slices are nowhere near the AMOS reference numbers
        benchmark.main(["--amos", str(fake_amos), "--out", str(out), "--n-boot", "50", "--check"])
    with pytest.raises(SystemExit):
        benchmark.main(["--amos", str(tmp_path), "--out", str(out)])
