"""Segment the liver in a 3D MRI volume and report its volume.

    python scripts/segment_volume.py scan.nii.gz --out results/
    python scripts/segment_volume.py dicom_series.zip --out results/ --model baseline
    python scripts/segment_volume.py path/to/dicom_folder/ --no-clean

Writes <name>_liver.nii.gz (uint8, 1 = liver) on the same voxel grid and affine as the input,
and prints the liver volume in mL.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liverseg.inference import load_model
from liverseg.volume import load_volume, save_mask_nifti, segment_volume


def _stem(path: str) -> str:
    name = os.path.basename(os.path.normpath(path))
    for ext in (".nii.gz", ".nii", ".zip"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return name


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help=".nii / .nii.gz file, or a DICOM series as a .zip or a folder")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--model", default="ours", choices=["ours", "baseline"])
    ap.add_argument("--no-clean", action="store_true", help="skip largest-component and hole-filling post-processing")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = ap.parse_args(argv)

    vol = load_volume(args.input)
    res = segment_volume(load_model(args.model), vol, clean=not args.no_clean)
    os.makedirs(args.out, exist_ok=True)
    out = save_mask_nifti(res.mask, vol, os.path.join(args.out, _stem(args.input) + "_liver.nii.gz"))
    summary = {
        "input": args.input,
        "mask": out,
        "model": args.model,
        "liver_volume_ml": round(res.volume_ml, 1),
        "slices": res.n_slices,
        "slices_with_liver": len(res.slices_with_liver),
        "spacing_mm": [round(s, 3) for s in vol.spacing],
        "orientation": "".join(vol.axcodes),
    }
    if args.json:
        print(json.dumps(summary, indent=1))
    else:
        print(
            f"{os.path.basename(args.input)}: liver volume {res.volume_ml:.1f} mL "
            f"({len(res.slices_with_liver)}/{res.n_slices} slices) -> {out}"
        )


if __name__ == "__main__":
    main()
