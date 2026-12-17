"""Reproducible AMOS benchmark: ours vs baseline, per patient, with confidence intervals and a paired test.

    python scripts/benchmark.py --amos path/to/amos_mri --out docs/
    python scripts/benchmark.py --amos path/to/amos_mri --check          # fail if Dice drifts from the reference
    python scripts/benchmark.py --amos path/to/amos_mri --tta            # also TTA calibration (about 8x slower)

The AMOS folder holds amos_XXXX_sYYY.npz slices (keys 'mri', 'seg') and is never committed.

Protocol (same as the original evaluation): every slice is resized to 128 x 128 (bilinear) and min-max scaled
to [-1, 1]; the mask is the logit > 0 (probability > 0.5); the ground truth is resized to 128 x 128 with
nearest-neighbour interpolation. Per-patient Dice pools intersection and sizes over all of a patient's slices.
HD95 and ASSD are in-plane surface distances in pixels at 128 x 128, pooled per patient. Dice at the native
resolution (prediction resized back, as in the app) is reported too. 95 % confidence intervals are percentile
bootstraps over patients (10,000 resamples, seed 0); the paired test is a two-sided Wilcoxon signed-rank test.

Calibration (reliability diagram, ECE, Brier) uses the probability at native resolution, over all pixels and
over the liver region (pixels where the prediction exceeds 0.01 or the ground truth is liver).

Writes docs/benchmark.md, docs/benchmark.json, docs/benchmark_dice.png, docs/benchmark_surface.png and
docs/reliability.png.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from matplotlib.axes import Axes

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liverseg.inference import IMG_SIZE, Model, load_model, preprocess
from liverseg.metrics import Reliability, bootstrap_ci, paired_test, pooled_dice, surface_distances

REFERENCE_DICE = {"ours": 0.913, "baseline": 0.827}  # per-patient Dice on AMOS, bundled seed-0 weights
TOLERANCE = 0.002
MODELS = ("ours", "baseline")
COLOURS = {"ours": "#257de0", "baseline": "#f47230"}  # categorical slots 1 and 2 (CVD-validated)
LABELS = {"ours": "This model", "baseline": "Baseline"}


def load_amos(folder: str) -> tuple:
    """Read the AMOS slices: native images and masks, plus the 128 x 128 network inputs and ground truth."""
    files = sorted(glob.glob(os.path.join(folder, "amos_*_s*.npz")))
    if not files:
        raise SystemExit(f"no amos_*_s*.npz files in {folder}")
    images, gts = [], []
    for f in files:
        with np.load(f) as d:
            images.append(d["mri"].astype(np.float32))
            gts.append(d["seg"] > 0)
    x = np.stack([preprocess(im) for im in images])
    g128 = np.stack(
        [cv2.resize(g.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0.5 for g in gts]
    )
    patients, gid = np.unique([re.sub(r"_s\d+\.npz$", "", os.path.basename(f)) for f in files], return_inverse=True)
    return images, gts, x, g128, gid, patients


@torch.no_grad()
def predict_128(net: Model, x: np.ndarray, bs: int = 64) -> np.ndarray:
    """Probabilities at 128 x 128 for preprocessed slices (N, 128, 128)."""
    out = [torch.sigmoid(net(torch.from_numpy(x[s : s + bs])[:, None]))[:, 0].numpy() for s in range(0, len(x), bs)]
    return np.concatenate(out)


def evaluate_model(net: Model, data: tuple, tta: bool = False) -> dict:
    """Per-patient Dice (128 px and native), HD95, ASSD and calibration for one model."""
    images, gts, x, g128, gid, _ = data
    prob128 = predict_128(net, x)
    pred128 = prob128 > 0.5
    dice = pooled_dice(pred128, g128, gid)
    hd95, assd = surface_distances(pred128, g128, gid)

    rel = {"all": Reliability(), "liver_region": Reliability()}
    inter_n, size_n = np.zeros(gid.max() + 1), np.zeros(gid.max() + 1)
    for p, im, g, k in zip(prob128, images, gts, gid, strict=True):
        h, w = im.shape
        prob = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)  # exactly what predict() returns
        m = prob > 0.5
        inter_n[k] += (m & g).sum()
        size_n[k] += m.sum() + g.sum()
        rel["all"].add(prob, g)
        rel["liver_region"].add(prob, g, (prob > 0.01) | g)
    out = {
        "dice": dice,
        "dice_native": 2 * inter_n / np.maximum(size_n, 1e-9),
        "hd95": hd95,
        "assd": assd,
        "reliability": rel,
    }

    if tta:
        from liverseg.uncertainty import tta_batch

        rt = {"all": Reliability(), "liver_region": Reliability()}
        for s in range(0, len(images), 16):
            for r, g in zip(tta_batch(net, images[s : s + 16]), gts[s : s + 16], strict=True):
                rt["all"].add(r.mean, g)
                rt["liver_region"].add(r.mean, g, (r.prob > 0.01) | (r.mean > 0.01) | g)
        out["reliability_tta"] = rt
    return out


def _fmt_ci(mean: float, lo: float, hi: float, d: int = 3) -> str:
    return f"{mean:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def _fmt_p(p: float) -> str:
    return "n/a" if p != p else (f"{p:.1e}" if p < 0.001 else f"{p:.3f}")


def summarise(res: dict, n_boot: int) -> dict:
    """Bootstrap CIs per model and paired tests of ours against the baseline."""
    s = {}
    for m in MODELS:
        s[m] = {
            k: dict(zip(("mean", "ci_low", "ci_high"), bootstrap_ci(res[m][k], n_boot), strict=True))
            for k in ("dice", "dice_native", "hd95", "assd")
        }
        for name, rel in [("", res[m]["reliability"])] + (
            [("_tta", res[m]["reliability_tta"])] if "reliability_tta" in res[m] else []
        ):
            s[m]["ece" + name] = {k: r.ece for k, r in rel.items()}
            s[m]["brier" + name] = {k: r.brier for k, r in rel.items()}
    s["paired_ours_minus_baseline"] = {
        k: paired_test(res["baseline"][k], res["ours"][k], n_boot) for k in ("dice", "dice_native", "hd95", "assd")
    }
    return s


def write_markdown(s: dict, n_patients: int, n_slices: int, path: str, seconds: float, n_boot: int = 10000) -> None:
    """Write the benchmark table as markdown."""
    o, b, d = s["ours"], s["baseline"], s["paired_ours_minus_baseline"]
    lines = [
        "# AMOS benchmark",
        "",
        f"AMOS22 MRI, **{n_patients} patients / {n_slices} slices** from hospitals never used for training, model "
        "selection or tuning. Bundled seed-0 weights trained with 30 labelled MRI patients. Generated by "
        f"`scripts/benchmark.py` in {seconds:.0f} s on CPU.",
        "",
        f"Mean over patients with a 95 % bootstrap confidence interval ({n_boot:,} resamples of patients). "
        "Differences are paired per patient; p is a two-sided Wilcoxon signed-rank test.",
        "",
        "| Metric | This model | Baseline | Difference (ours − baseline) | p | Patients better with ours |",
        "|---|---|---|---|---|---|",
    ]
    rows = [
        ("Dice ↑ (128 × 128, reference protocol)", "dice", 3, True),
        ("Dice ↑ (native resolution)", "dice_native", 3, True),
        ("HD95 ↓ (pixels at 128 × 128)", "hd95", 1, False),
        ("ASSD ↓ (pixels at 128 × 128)", "assd", 2, False),
    ]
    for label, k, dp, higher in rows:
        t = d[k]
        better = t["b_better"] if higher else t["a_better"]
        lines.append(
            f"| {label} | {_fmt_ci(o[k]['mean'], o[k]['ci_low'], o[k]['ci_high'], dp)} | "
            f"{_fmt_ci(b[k]['mean'], b[k]['ci_low'], b[k]['ci_high'], dp)} | "
            f"{t['mean_diff']:+.{dp}f} [{t['ci_low']:+.{dp}f}, {t['ci_high']:+.{dp}f}] | "
            f"{_fmt_p(t['wilcoxon_p'])} | {better} / {t['n']} |"
        )
    lines += ["", "## Calibration (single pass, native resolution)", "", "| | This model | Baseline |", "|---|---|---|"]
    for key, label in (("ece", "ECE"), ("brier", "Brier score")):
        for region in ("all", "liver_region"):
            lines.append(f"| {label}, {region.replace('_', ' ')} | {o[key][region]:.3f} | {b[key][region]:.3f} |")
    if "ece_tta" in o:
        for region in ("all", "liver_region"):
            lines.append(
                f"| ECE with TTA mean, {region.replace('_', ' ')} | {o['ece_tta'][region]:.3f} | "
                f"{b['ece_tta'][region]:.3f} |"
            )
    lines += [
        "",
        "![Per-patient Dice](benchmark_dice.png)",
        "",
        "![Surface distances](benchmark_surface.png)",
        "",
        "![Reliability](reliability.png)",
        "",
        "*HD95 and ASSD are 2D in-plane distances at the network's 128 × 128 resolution, pooled over each "
        "patient's slices; a slice where only one of prediction and ground truth has liver counts as the "
        "image diagonal (181 px). Pixel sizes differ between scans, so these are not millimetres.*",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def plot_dice(res: dict, s: dict, path: str) -> None:
    """Paired per-patient Dice, baseline vs ours."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, b = res["baseline"]["dice"], res["ours"]["dice"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for y0, y1 in zip(a, b, strict=True):
        ax.plot([0, 1], [y0, y1], color="#bdbdbd", lw=1, zorder=1)
    ax.scatter(np.zeros_like(a), a, s=36, color=COLOURS["baseline"], edgecolor="white", lw=1.5, zorder=2)
    ax.scatter(np.ones_like(b), b, s=36, color=COLOURS["ours"], edgecolor="white", lw=1.5, zorder=2)
    for x, m in ((0, "baseline"), (1, "ours")):
        mean = s[m]["dice"]["mean"]
        ax.plot([x - 0.12, x + 0.12], [mean, mean], color="#191919", lw=2, zorder=3)
        ax.annotate(
            f"mean {mean:.3f}",
            (x + (0.16 if x else -0.16), mean),
            va="center",
            ha="left" if x else "right",
            fontsize=9,
            color="#191919",
        )
    ax.set_xticks([0, 1], [LABELS["baseline"], LABELS["ours"]], fontsize=10, color="#191919")
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Per-patient Dice", color="#666666")
    d = s["paired_ours_minus_baseline"]["dice"]
    ax.set_title(
        f"AMOS, {len(a)} patients: ours better for {d['b_better']}/{d['n']}\n"
        f"difference {d['mean_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], "
        f"Wilcoxon p = {_fmt_p(d['wilcoxon_p'])}",
        fontsize=10,
        color="#191919",
    )
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_surface(res: dict, path: str) -> None:
    """Per-patient HD95 and ASSD, box plot plus points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    rng = np.random.default_rng(0)
    for ax, key, title in zip(axes, ("hd95", "assd"), ("HD95 (px) ↓", "ASSD (px) ↓"), strict=True):
        for x, m in enumerate(("baseline", "ours")):
            v = res[m][key]
            ax.boxplot(
                v,
                positions=[x],
                widths=0.45,
                showfliers=False,
                medianprops={"color": "#191919", "lw": 2},
                boxprops={"color": "#999999"},
                whiskerprops={"color": "#999999"},
                capprops={"color": "#999999"},
            )
            ax.scatter(
                x + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=COLOURS[m], edgecolor="white", lw=1, zorder=3
            )
        ax.set_xticks([0, 1], [LABELS["baseline"], LABELS["ours"]], fontsize=10, color="#191919")
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_yscale("log")
        ticks = [1, 2, 5, 10, 20, 50]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        _style(ax)
    fig.suptitle("Boundary error per patient on AMOS (log scale; lower is better)", fontsize=10.5, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(res: dict, path: str) -> None:
    """Reliability diagram in the liver region, single pass (and TTA mean if measured)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("reliability", "Single pass")] + (
        [("reliability_tta", "TTA mean")] if "reliability_tta" in res["ours"] else []
    )
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.3), squeeze=False)
    for ax, (key, title) in zip(axes[0], keys, strict=True):
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="perfect calibration")
        for m in MODELS:
            r = res[m][key]["liver_region"]
            ok = r.count > 0
            ax.plot(
                r.mean_prob[ok],
                r.frequency[ok],
                "o-",
                ms=5,
                lw=2,
                color=COLOURS[m],
                mec="white",
                mew=1,
                label=f"{LABELS[m]} (ECE {r.ece:.3f})",
            )
        ax.set_title(f"{title}, liver region", fontsize=10, color="#191919")
        ax.set_xlabel("Predicted liver probability", color="#666666")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=8.5, frameon=False)
        _style(ax)
    axes[0][0].set_ylabel("Observed liver frequency", color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _jsonable(s: object) -> object:
    if isinstance(s, dict):
        return {k: _jsonable(v) for k, v in s.items()}
    if isinstance(s, (np.floating, float)):
        return None if s != s else round(float(s), 5)
    if isinstance(s, np.integer):
        return int(s)
    return s


def main(argv: list[str] | None = None) -> dict:
    """Command-line entry point; returns the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amos", required=True, help="folder with amos_*_s*.npz slices")
    ap.add_argument("--out", default="docs", help="where to write the table, JSON and figures (default: docs)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--tta", action="store_true", help="also measure calibration of the TTA mean (slower)")
    ap.add_argument(
        "--check",
        action="store_true",
        help=f"exit with an error if per-patient Dice differs from {REFERENCE_DICE} by more than {TOLERANCE}",
    )
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    data = load_amos(args.amos)
    gid, patients = data[4], data[5]
    print(f"AMOS: {len(patients)} patients, {len(gid)} slices")
    res = {}
    for m in MODELS:
        res[m] = evaluate_model(load_model(m), data, tta=args.tta)
        print(
            f"{m:9s} Dice {np.mean(res[m]['dice']):.4f}  native {np.mean(res[m]['dice_native']):.4f}  "
            f"HD95 {np.mean(res[m]['hd95']):.2f}  ASSD {np.mean(res[m]['assd']):.2f}"
        )
    s = summarise(res, args.n_boot)
    seconds = time.time() - t0

    os.makedirs(args.out, exist_ok=True)
    write_markdown(s, len(patients), len(gid), os.path.join(args.out, "benchmark.md"), seconds, args.n_boot)
    plot_dice(res, s, os.path.join(args.out, "benchmark_dice.png"))
    plot_surface(res, os.path.join(args.out, "benchmark_surface.png"))
    plot_reliability(res, os.path.join(args.out, "reliability.png"))
    out = {
        "protocol": "128x128 bilinear + per-slice min-max; logit > 0; GT nearest to 128; per-patient pooled",
        "patients": len(patients),
        "slices": int(len(gid)),
        "summary": s,
        "per_patient": {
            m: {
                k: dict(zip(patients.tolist(), res[m][k].tolist(), strict=True))
                for k in ("dice", "dice_native", "hd95", "assd")
            }
            for m in MODELS
        },
    }
    with open(os.path.join(args.out, "benchmark.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
        f.write("\n")
    print(f"wrote {args.out}/benchmark.md, benchmark.json and figures in {seconds:.0f} s")

    if args.check:
        bad = {m: s[m]["dice"]["mean"] for m in MODELS if abs(s[m]["dice"]["mean"] - REFERENCE_DICE[m]) > TOLERANCE}
        if bad:
            raise SystemExit(f"Dice differs from the reference {REFERENCE_DICE} by more than {TOLERANCE}: {bad}")
        print(f"check passed: Dice within ±{TOLERANCE} of {REFERENCE_DICE}")
    return s


if __name__ == "__main__":
    main()
