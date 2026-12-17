"""Reference outputs from the Python package, for checking the browser port (web/liverseg.js).

    python web/tools/make_reference.py /tmp/webref      # then: node web/tools/check.mjs /tmp/webref

Uses the same fp32 ONNX models as the web demo. Writes float32 .bin arrays and reference.json.
"""

import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from liverseg.inference import dice, load_image, predict, preprocess  # noqa: E402
from liverseg.onnx_backend import load_onnx_model  # noqa: E402
from liverseg.quality import assess, check_input, image_stats  # noqa: E402
from liverseg.uncertainty import tta_predict  # noqa: E402


def main(out: str) -> None:
    """Write reference arrays and summary values for the examples and a few bad inputs."""
    os.makedirs(out, exist_ok=True)
    ex_dir = os.path.join(ROOT, "examples")
    nets = {m: load_onnx_model(m, "fp32") for m in ("ours", "baseline")}
    ref: dict = {"examples": [], "bad_inputs": []}
    for e in json.load(open(os.path.join(ex_dir, "examples.json"))):
        img = load_image(os.path.join(ex_dir, e["image"]))
        gt = np.array(Image.open(os.path.join(ex_dir, e["mask"])).convert("L")) > 127
        stem = e["image"][:-4]
        tta = tta_predict(nets["ours"], img)
        base = predict(nets["baseline"], img)
        preprocess(img).astype(np.float32).tofile(os.path.join(out, f"{stem}_x.bin"))
        tta.prob.astype(np.float32).tofile(os.path.join(out, f"{stem}_prob.bin"))
        tta.mean.astype(np.float32).tofile(os.path.join(out, f"{stem}_mean.bin"))
        tta.var.astype(np.float32).tofile(os.path.join(out, f"{stem}_var.bin"))
        ref["examples"].append(
            {
                "image": e["image"],
                "mask": e["mask"],
                "w": int(img.shape[1]),
                "h": int(img.shape[0]),
                "dice_ours": dice(tta.mask, gt),
                "dice_baseline": dice(base.mask, gt),
                "uncertain_fraction": tta.uncertain_fraction(),
                "flags": [f.code for f in assess(img, tta)],
                "stats": image_stats(img),
            }
        )
    good = load_image(os.path.join(ex_dir, "amos_0517_s075.png"))
    rng = np.random.default_rng(0)
    bad = {
        "inverted": 255 - good,
        "noise": (rng.random((200, 200)) * 255).round(),
        "gradient": np.tile(np.linspace(0, 1, 200) ** 2 * 255, (200, 1)).round(),  # not centred on a threshold
        "blank": np.full((64, 64), 7.0),
        "mask": np.array(Image.open(os.path.join(ex_dir, "amos_0517_s075_gt.png")).convert("L"), np.float32),
    }
    for name, a in bad.items():
        a = a.astype(np.float32)
        a.tofile(os.path.join(out, f"bad_{name}.bin"))
        ref["bad_inputs"].append(
            {"name": name, "w": int(a.shape[1]), "h": int(a.shape[0]), "flags": [f.code for f in check_input(a)]}
        )
    json.dump(ref, open(os.path.join(out, "reference.json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/webref")
