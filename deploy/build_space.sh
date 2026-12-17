#!/usr/bin/env bash
# Assemble the static Hugging Face Space (in-browser demo) into the folder given as $1.
#   bash deploy/build_space.sh space          # needs torch + onnx + onnxruntime to export the fp32 models
# The page runs the fp32 ONNX models with onnxruntime-web; the models are exported from the .pt weights here,
# not committed. See web/README.md.
set -euo pipefail
out="${1:-space}"
root="$(cd "$(dirname "$0")/.." && pwd)"
rm -rf "$out" && mkdir -p "$out/models" "$out/examples"
cp "$root"/web/index.html "$root"/web/app.js "$root"/web/liverseg.js "$root"/web/colormaps.js "$root"/web/tta_noise.bin "$out/"
cp "$root"/examples/*.png "$root"/examples/examples.json "$root"/examples/LICENSE.md "$out/examples/"
if [ -f "$root/weights/onnx/ours.onnx" ] && [ -f "$root/weights/onnx/baseline.onnx" ]; then
  cp "$root/weights/onnx/ours.onnx" "$root/weights/onnx/baseline.onnx" "$out/models/"
else
  python "$root/scripts/export_onnx.py" --out "$out/models"
fi
cp "$root/weights/LICENSE.md" "$out/models/LICENSE.md"
cp "$root/LICENSE" "$out/LICENSE"
cat "$root/deploy/hf_space_header.md" "$root/web/SPACE_README.md" > "$out/README.md"
echo "built $out: $(du -sh "$out" | cut -f1)"
