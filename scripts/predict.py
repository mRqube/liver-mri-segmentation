"""Segment one image or a folder of images from the command line.

    python scripts/predict.py examples/amos_0591_s044.png --out results/
    python scripts/predict.py my_slices/ --out results/ --model baseline

For each input it writes <name>_mask.png (0/255), <name>_overlay.png and <name>_confidence.png,
and prints the liver area and mean confidence.
"""

import argparse
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liverseg.inference import load_image, load_model, predict
from liverseg.visualize import confidence_overlay, mask_overlay

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="an image file or a folder of images")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--model", default="ours", choices=["ours", "baseline"])
    args = ap.parse_args(argv)

    if os.path.isdir(args.input):
        files = sorted(
            os.path.join(args.input, f)
            for f in os.listdir(args.input)
            if f.lower().endswith(EXTS) and not f.lower().endswith("_gt.png")
        )
    else:
        files = [args.input]
    if not files:
        sys.exit("no images found")

    os.makedirs(args.out, exist_ok=True)
    net = load_model(args.model)
    for f in files:
        image = load_image(f)
        pred = predict(net, image)
        stem = os.path.join(args.out, os.path.splitext(os.path.basename(f))[0])
        Image.fromarray(pred.mask.astype("uint8") * 255).save(stem + "_mask.png")
        Image.fromarray(mask_overlay(image, pred.prob)).save(stem + "_overlay.png")
        Image.fromarray(confidence_overlay(image, pred.prob)).save(stem + "_confidence.png")
        print(
            f"{os.path.basename(f)}: liver {pred.area_percent:.1f}% of slice, "
            f"mean confidence {pred.mean_confidence:.2f}"
        )


if __name__ == "__main__":
    main()
