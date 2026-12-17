# Liver MRI Segmentation with Few Labels

[![tests](https://github.com/YOUR_GITHUB_USERNAME/liver-mri-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_GITHUB_USERNAME/liver-mri-segmentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Gradio](https://img.shields.io/badge/demo-Gradio-orange)
![Code: MIT](https://img.shields.io/badge/code-MIT-green)

This web app and toolkit segments the **liver on abdominal MRI**. Its 2D U-Net was trained mostly on **CT**, with only **30 labelled MRI patients** and synthetic MRI made by a diffusion model. Upload a slice to get the liver mask, a confidence map, and a side-by-side comparison with a baseline model.

**Live demo:** https://huggingface.co/spaces/YOUR_HF_USERNAME/liver-mri-segmentation

![App screenshot](docs/app_screenshot.png)

> ⚠️ Research and portfolio project. Not a medical device. Do not use it for diagnosis or treatment.

## Why this is hard

Hospitals have many liver outlines drawn on CT, but very few on MRI, because labelling MRI is slow and expensive. A model trained only on CT fails on MRI: it reaches a Dice of about **0.08**. The aim is a good MRI model from a handful of labelled MRI patients.

## How it works

Each training batch of 32 slices mixes three sources:

| Slices per batch | Source | Why |
|---|---|---|
| 16 | Real CT with **GIN** (random-convolution intensity augmentation) | Learns liver shape without depending on CT contrast |
| 8 | Real MRI from the few labelled patients | Anchors the model to real MRI |
| 8 | **Synthetic MRI** from a diffusion model guided by the CT liver mask and Canny edges | Many MRI-like images with exact masks |

The segmenter is a 2D U-Net with 4.9 million parameters and a 128 × 128 input, trained with BCE + Dice loss for 100 epochs. The diffusion generator learns from the same few labelled MRI patients, so no extra labels are used.

## Results

Per-patient Dice, mean of 3 training seeds. **Held-out MRI** is 46 patients. **AMOS** is 34 MRI patients from hospitals never used for training or tuning.

| Labelled MRI patients | Baseline (real CT + real MRI) | Real + synthetic | **This model** |
|---|---|---|---|
| 5 | 0.808 / 0.815 | 0.872 / 0.782 | **0.876 / 0.911** |
| 15 | 0.884 / 0.823 | 0.906 / 0.835 | **0.907 / 0.917** |
| 30 | 0.910 / 0.837 | 0.921 / 0.844 | **0.918 / 0.917** |

*Each cell is held-out MRI / AMOS.*

![Label efficiency](docs/label_efficiency.png)

- **On unseen hospitals** the model stays above 0.91 Dice with as few as 5 labelled patients. The baseline is 0.08–0.10 lower.
- **Boundaries** are tighter: HD95 on AMOS drops from about 15 pixels to about 8.
- **Within the same hospitals**, the gain is large with 5 patients (+0.068) and almost disappears with 30.

The bundled weights are the 30-patient models from seed 0. On AMOS they score 0.913 (this model) and 0.827 (baseline).

### Baseline comparison

The baseline is the same U-Net and the same data, without synthetic MRI and GIN. These are AMOS slices; the dashed white line is the ground truth.

![Baseline comparison](docs/baseline_comparison.jpg)

### Failure cases

![Failure cases](docs/failure_cases.jpg)

- **AMOS 0544:** the liver is much brighter than in the T2 training scans. The model finds only its outer edge, and the confidence map shows the doubt.
- **AMOS 0556:** the vessels are bright, as in a contrast-enhanced scan. The model misses the back of the liver near the kidney, and the baseline does better on this slice.

**Limitations:** the model was trained on T2-weighted MRI only. It works on single 2D slices at 128 × 128, with no 3D context. Slices near the top and bottom of the liver are the hardest.

## Quick start

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/liver-mri-segmentation.git
cd liver-mri-segmentation
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements.txt
python app.py                                          # open http://127.0.0.1:7860
```

No GPU is needed: one slice takes about 0.1 s on a laptop CPU.

### Command line

```bash
python scripts/predict.py examples/ --out results/              # a whole folder
python scripts/predict.py my_slice.dcm --model baseline        # one DICOM, baseline model
```

For each image this writes `_mask.png`, `_overlay.png` and `_confidence.png`.

### Python

```python
from liverseg import load_image, load_model, predict

net = load_model("ours")                 # or "baseline"
pred = predict(net, load_image("examples/amos_0591_s044.png"))
pred.mask              # boolean liver mask at the input size
pred.prob              # probability map, 0..1
pred.area_percent, pred.mean_confidence, pred.uncertain_percent
```

### Docker

```bash
docker build -t liver-mri .
docker run -p 7860:7860 liver-mri
```

## Input the model expects

- An axial abdominal MRI slice at liver level, preferably **T2-weighted**.
- **Radiological orientation:** the patient's right on the image's left, so the liver appears on the left side of the image.
- PNG, JPG, BMP, TIFF (8- or 16-bit) or DICOM.

Preprocessing matches training exactly: bilinear resize to 128 × 128, then per-slice min-max scaling to [−1, 1].

## Project structure

```
app.py                    Gradio web app
liverseg/
  model.py                2D U-Net (GroupNorm, SiLU)
  inference.py            loading, preprocessing, prediction, Dice
  visualize.py            mask and confidence overlays
scripts/predict.py        command-line batch prediction
tests/                    pytest: shapes, model loading, Dice regression on the examples
weights/                  two trained models (about 19.6 MB each) + licence
examples/                 6 AMOS slices with ground-truth masks + licence
docs/                     figures used in this README
.github/workflows/        CI (lint + tests) and automatic deploy to Hugging Face
Dockerfile
```

## Testing

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
```

The tests check that each bundled example keeps its Dice within ±0.01, so a change that breaks preprocessing is caught immediately.

## Deploying to Hugging Face Spaces

Every push to `main` that passes the tests is deployed automatically by `.github/workflows/deploy-hf.yml`. Set it up once:

1. Create a Hugging Face **access token** with write permission.
2. In this GitHub repository, open **Settings → Secrets and variables → Actions**:
   - add the secret `HF_TOKEN` (your token);
   - add the variable `HF_SPACE` (`YOUR_HF_USERNAME/liver-mri-segmentation`).
3. Push, or run the workflow by hand from the **Actions** tab.

The workflow creates the Space if it doesn't exist. It runs free on CPU basic hardware.

## Tech stack

PyTorch · OpenCV · NumPy · Gradio · pydicom · pytest · ruff · GitHub Actions · Docker · Hugging Face Spaces

## Data and licences

- **Code:** MIT (see `LICENSE`).
- **Model weights:** CC BY-NC-SA 4.0, non-commercial only. They were trained on LiTS, CHAOS and CirrMRI600+, whose terms restrict commercial use. See `weights/LICENSE.md`.
- **Example images:** AMOS22 (Ji et al., NeurIPS 2022), CC BY 4.0. See `examples/LICENSE.md`.

## Author

**Md Rageb Rownok**, CSE (AI/ML), Daffodil International University, Bangladesh. This project builds on my undergraduate thesis research, done with Amirul Islam.
