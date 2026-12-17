"""Pick the high-uncertainty threshold without labels, on training-distribution MRI slices.

    python scripts/fit_uncertainty_threshold.py data/quality_subset.npz --key chaos --key cirr --quantile 0.9

The threshold is the given quantile of ``TTAResult.uncertain_fraction`` over slices where the model finds
liver, so about (1 - quantile) of in-distribution slices are flagged. No ground truth and no test data are
used. The result is copied into ``liverseg/quality.py`` (UNCERTAIN_FRACTION_THR).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liverseg.inference import load_model
from liverseg.uncertainty import tta_batch


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help=".npz with stacks of 2D training-distribution MRI slices")
    ap.add_argument("--key", action="append", help="array(s) to use (default: all)")
    ap.add_argument("--quantile", type=float, default=0.9)
    args = ap.parse_args(argv)

    data = np.load(args.npz)
    imgs = [a.astype(np.float32) for k in (args.key or data.files) for a in data[k]]
    net = load_model("ours")
    u = []
    for s in range(0, len(imgs), 16):
        u += [r.uncertain_fraction() for r in tta_batch(net, imgs[s : s + 16]) if r.mask.any()]
    u = np.array(u)
    print(f"{len(u)} slices with liver out of {len(imgs)}")
    print("percentiles 50/75/90/95:", np.round(np.percentile(u, [50, 75, 90, 95]), 3))
    print(f"threshold at q={args.quantile}: {np.quantile(u, args.quantile):.3f}")


if __name__ == "__main__":
    main()
