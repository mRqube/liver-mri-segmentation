# In-browser demo

The live demo is a static page: the fp32 ONNX model runs in the visitor's browser with
[ONNX Runtime Web](https://onnxruntime.ai/) (WebAssembly), so it is free to host and images never leave the device.

| File | What it is |
|---|---|
| `liverseg.js` | JavaScript port of the preprocessing, 8-pass test-time augmentation and quality flags (no DOM) |
| `app.js`, `index.html` | page logic and layout |
| `colormaps.js` | OpenCV's inferno and viridis maps, so overlays match the Gradio app |
| `tta_noise.bin` | the exact noise field the Python package uses for its noisy TTA variant (numpy `default_rng(7)`) |
| `tools/` | checks the port against the Python package |

Build and preview locally:

```bash
bash deploy/build_space.sh space          # exports the fp32 ONNX models, assembles the site
python -m http.server -d space 8000       # open http://localhost:8000
```

Check the port against Python (preprocessing, probabilities, TTA, uncertainty score, Dice, flags):

```bash
python web/tools/make_reference.py /tmp/webref
cd web/tools && npm install && node check.mjs /tmp/webref
```

Measured: preprocessing matches to 6 × 10⁻⁸, probabilities to 10⁻³, and the six examples give the same Dice and
flags as the Python package (also in headless Chrome). The static INT8 model is **not** used in the browser:
onnxruntime-web executes the quantised graph differently from onnxruntime on CPU (probabilities differ by up to 0.5 per
pixel), so it is not the model that was evaluated.

The page covers 2D slices (PNG / JPG). DICOM, 3D volumes and the API are in the full app (`app.py`, docker-compose).
