"""Measure calibration and the usefulness of TTA uncertainty and quality flags on AMOS.

    python scripts/evaluate_uncertainty.py --amos path/to/amos_mri --out docs/
    python scripts/evaluate_uncertainty.py --amos path/to/amos_mri --flag-sets data/quality_subset.npz

The AMOS folder holds amos_XXXX_sYYY.npz files with keys 'mri' and 'seg' (never committed to the repo).
Writes docs/reliability.png and docs/uncertainty_amos.json (the numbers quoted in the README).

--flag-sets: optional .npz whose arrays are stacks of 2D slices (e.g. CT, T1). The script reports how
often each set is flagged, as a check of what the input checks can and cannot catch.
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liverseg.inference import Model, load_model
from liverseg.metrics import Reliability, dice, roc_auc
from liverseg.quality import assess
from liverseg.uncertainty import tta_batch


def evaluate(net: Model, files: list[str], chunk: int = 16) -> tuple[dict, list[dict]]:
    """TTA on every AMOS slice: calibration accumulators and one row of metrics and flags per slice."""
    rel = {k: Reliability() for k in ("single_all", "tta_all", "single_roi", "tta_roi")}
    rows = []
    for s in range(0, len(files), chunk):
        batch = [np.load(f) for f in files[s : s + chunk]]
        imgs = [b["mri"].astype(np.float32) for b in batch]
        for f, img, b, r in zip(files[s : s + chunk], imgs, batch, tta_batch(net, imgs), strict=True):
            gt = b["seg"] > 0
            roi = (r.prob > 0.01) | (r.mean > 0.01) | gt
            rel["single_all"].add(r.prob, gt)
            rel["tta_all"].add(r.mean, gt)
            rel["single_roi"].add(r.prob, gt, roi)
            rel["tta_roi"].add(r.mean, gt, roi)
            flags = assess(img, r)
            rows.append(
                {
                    "slice": os.path.basename(f)[:-4],
                    "dice": dice(r.mask, gt),
                    "dice_tta_mean": dice(r.mean > 0.5, gt),
                    "uncertain_fraction": r.uncertain_fraction(),
                    "mean_std_in_mask": float(r.std[r.mask].mean()) if r.mask.any() else 0.0,
                    "flags": [fl.code for fl in flags],
                    "inter": int((r.mask & gt).sum()),
                    "sum": int(r.mask.sum() + gt.sum()),
                    "inter_tta": int(((r.mean > 0.5) & gt).sum()),
                    "sum_tta": int((r.mean > 0.5).sum() + gt.sum()),
                }
            )
    return rel, rows


def patient_dice(rows: list[dict], key: str = "") -> float:
    """Mean per-patient pooled Dice from per-slice rows (key "" for the single pass, "_tta" for the TTA mean)."""
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        p = r["slice"][:9]
        acc[p][0] += r["inter" + key]
        acc[p][1] += r["sum" + key]
    return float(np.mean([2 * i / s if s else 1.0 for i, s in acc.values()]))


def summarise(rows: list[dict], rel: dict, bad_thr: float = 0.8) -> dict:
    """Calibration, uncertainty-vs-error AUROC and flag statistics for one model."""
    d = np.array([r["dice"] for r in rows])
    u = np.array([r["uncertain_fraction"] for r in rows])
    flagged = np.array(["high_uncertainty" in r["flags"] for r in rows])
    anyflag = np.array([bool(r["flags"]) for r in rows])
    return {
        "patient_dice": patient_dice(rows),
        "patient_dice_tta_mean_mask": patient_dice(rows, "_tta"),
        "slices": len(rows),
        "ece_all_pixels": rel["single_all"].ece,
        "ece_all_pixels_tta": rel["tta_all"].ece,
        "ece_liver_region": rel["single_roi"].ece,
        "ece_liver_region_tta": rel["tta_roi"].ece,
        "brier_liver_region": rel["single_roi"].brier,
        "brier_liver_region_tta": rel["tta_roi"].brier,
        "auroc_uncertainty_vs_bad_slice": roc_auc(u, d < bad_thr),
        "bad_slice_threshold": bad_thr,
        "bad_slices": int((d < bad_thr).sum()),
        "high_uncertainty_flagged": int(flagged.sum()),
        "mean_dice_flagged": float(d[flagged].mean()) if flagged.any() else float("nan"),
        "mean_dice_unflagged": float(d[~flagged].mean()),
        "bad_slices_caught_by_flag": float(flagged[d < bad_thr].mean()) if (d < bad_thr).any() else float("nan"),
        "any_flag_rate": float(anyflag.mean()),
        "flag_counts": {
            c: int(sum(c in r["flags"] for r in rows)) for c in sorted({c for r in rows for c in r["flags"]})
        },
    }


def plot(rels: dict, path: str) -> None:
    """Reliability diagram (single pass and TTA mean) for both models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    colours = {"ours": "#2a9d8f", "baseline": "#e76f51"}
    for ax, key, title in zip(axes, ("single_roi", "tta_roi"), ("Single pass", "TTA mean"), strict=True):
        ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect calibration")
        for name, rel in rels.items():
            r = rel[key]
            ok = r.count > 0
            ax.plot(
                r.mean_prob[ok], r.frequency[ok], "o-", ms=4, color=colours[name], label=f"{name} (ECE {r.ece:.3f})"
            )
        ax.set_title(f"{title}, liver region")
        ax.set_xlabel("predicted liver probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel("observed liver frequency")
    fig.suptitle("Reliability on AMOS (34 patients, 1,863 slices, unseen hospitals)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def flag_rates(path: str, nets: dict) -> dict:
    """How often each slice stack in an .npz gets an input error or any flag."""
    sets = np.load(path)
    out = {}
    for name in sets.files:
        imgs = [a.astype(np.float32) for a in sets[name]]
        res = []
        for s in range(0, len(imgs), 16):
            res += tta_batch(nets["ours"], imgs[s : s + 16])
        codes = [[f.code for f in assess(i, r)] for i, r in zip(imgs, res, strict=True)]
        out[name] = {
            "slices": len(imgs),
            "input_error_rate": float(
                np.mean(
                    [
                        any(
                            c
                            in (
                                "no_background",
                                "mostly_empty",
                                "too_bright",
                                "no_structure",
                                "noisy",
                                "few_values",
                                "blank",
                            )
                            for c in cs
                        )
                        for cs in codes
                    ]
                )
            ),
            "any_flag_rate": float(np.mean([bool(cs) for cs in codes])),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amos", required=True, help="folder with amos_*.npz slices")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--flag-sets", help="optional .npz of extra slice stacks to measure flag rates on")
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.amos, "amos_*_s*.npz")))
    if not files:
        sys.exit(f"no amos_*_s*.npz files in {args.amos}")
    nets = {k: load_model(k) for k in ("ours", "baseline")}
    rels, summary = {}, {}
    for name, net in nets.items():
        t = time.time()
        rel, rows = evaluate(net, files)
        rels[name] = rel
        summary[name] = summarise(rows, rel)
        summary[name]["seconds"] = round(time.time() - t, 1)
        print(name, json.dumps(summary[name], indent=1))
    mirrored = []  # every 4th AMOS slice, mirrored left-right: are flipped inputs flagged?
    for f in files[::4]:
        mirrored.append(np.ascontiguousarray(np.load(f)["mri"].astype(np.float32)[:, ::-1]))
    res = tta_batch(nets["ours"], mirrored)
    summary["amos_mirrored_flag_rate"] = float(
        np.mean([bool(assess(i, r)) for i, r in zip(mirrored, res, strict=True)])
    )
    print("mirrored AMOS slices flagged:", summary["amos_mirrored_flag_rate"])
    if args.flag_sets:
        summary["flag_rates_other_inputs"] = flag_rates(args.flag_sets, nets)
        print(json.dumps(summary["flag_rates_other_inputs"], indent=1))

    os.makedirs(args.out, exist_ok=True)
    plot(rels, os.path.join(args.out, "reliability.png"))
    with open(os.path.join(args.out, "uncertainty_amos.json"), "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
