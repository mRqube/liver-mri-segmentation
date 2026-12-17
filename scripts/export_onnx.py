"""Export the bundled models to ONNX (fp32), and optionally build the INT8 variants.

    python scripts/export_onnx.py                                   # weights/onnx/{ours,baseline}.onnx
    python scripts/export_onnx.py --out /models                     # elsewhere (e.g. a Docker build stage)
    python scripts/export_onnx.py --dynamic-int8                    # + {name}.int8dyn.onnx (for the latency study)
    python scripts/export_onnx.py --calibration slices.npz --key mri_t2_training   # rebuild {name}.int8.onnx

The fp32 files are built from the .pt weights and not committed. The static INT8 files ({name}.int8.onnx) are
committed, because calibrating them needs training-distribution MRI slices that are not in the repository.
All .onnx files are derived from the bundled weights and carry their CC BY-NC-SA 4.0 licence.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liverseg.inference import MODELS, forward_probs, load_model, preprocess
from liverseg.onnx_backend import (
    ONNX_DIR,
    OnnxModel,
    export_onnx,
    onnx_path,
    quantize_dynamic_int8,
    quantize_static_int8,
)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=ONNX_DIR, help=f"output folder (default: {ONNX_DIR})")
    ap.add_argument("--dynamic-int8", action="store_true", help="also build dynamic INT8 models (slow on CPU)")
    ap.add_argument("--calibration", help=".npz of training-distribution MRI slices to (re)build static INT8")
    ap.add_argument("--key", action="append", help="array(s) in the calibration .npz (default: all)")
    ap.add_argument("--n-calib", type=int, default=64, help="calibration slices (default: 64)")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(0)
    probe = np.stack([preprocess(rng.random((160, 140)).astype(np.float32)) for _ in range(4)])
    calib = None
    if args.calibration:
        data = np.load(args.calibration)
        pool = np.concatenate([data[k] for k in (args.key or data.files)]).astype(np.float32)
        pick = rng.choice(len(pool), min(args.n_calib, len(pool)), replace=False)
        calib = np.stack([preprocess(pool[i]) for i in pick])

    for name in MODELS:
        path = export_onnx(name, onnx_path(name, folder=args.out))
        diff = np.abs(forward_probs(OnnxModel(path), probe) - forward_probs(load_model(name), probe)).max()
        print(f"{name}: {path} ({os.path.getsize(path) / 1e6:.1f} MB), max |p_onnx - p_torch| = {diff:.1e}")
        if args.dynamic_int8:
            q = quantize_dynamic_int8(path, onnx_path(name, "int8dyn", args.out))
            print(f"{name}: {q} ({os.path.getsize(q) / 1e6:.1f} MB, dynamic INT8)")
        if calib is not None:
            q = quantize_static_int8(path, calib, onnx_path(name, "int8", args.out))
            print(f"{name}: {q} ({os.path.getsize(q) / 1e6:.1f} MB, static INT8, {len(calib)} calibration slices)")
    print("Licence: derived from the bundled weights, CC BY-NC-SA 4.0 (non-commercial). See weights/LICENSE.md.")


if __name__ == "__main__":
    main()
