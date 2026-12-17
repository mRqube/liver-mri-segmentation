# Liver MRI Segmentation with Few Labels

[![tests](https://github.com/mRqube/liver-mri-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/mRqube/liver-mri-segmentation/actions/workflows/ci.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/mRqube/liver-mri-segmentation/badges/coverage.json)](https://github.com/mRqube/liver-mri-segmentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Ruff](https://img.shields.io/badge/lint-ruff-261230)
![mypy](https://img.shields.io/badge/types-mypy-2a6db2)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Gradio](https://img.shields.io/badge/demo-Gradio-orange)
![Code: MIT](https://img.shields.io/badge/code-MIT-green)

This web app and toolkit segments the **liver on abdominal MRI**. Its 2D U-Net was trained mostly on **CT**, with only **30 labelled MRI patients** and synthetic MRI made by a diffusion model. Upload a single slice to get the liver mask, a confidence map and a side-by-side comparison with a baseline model, or upload a whole **3D scan (NIfTI or DICOM series)** to get a 3D liver mask and the **liver volume in mL**.

**Live demo:** https://huggingface.co/spaces/mRqube/liver-mri-segmentation — runs **in your browser** (ONNX Runtime Web): no server, and images never leave your device. The full Gradio app below (3D volumes, DICOM, API) runs locally or with docker-compose.

![App screenshot](docs/app_screenshot.png)

> ⚠️ Research and portfolio project. Not a medical device. Do not use it for diagnosis or treatment.

**Documentation:** [model card](MODEL_CARD.md) (intended use, data, metrics, failure modes) · [architecture and method](docs/ARCHITECTURE.md) (diagrams, synthetic MRI + GIN, limitations) · [benchmark](docs/benchmark.md) · [CPU latency](docs/latency.md) · [changelog](CHANGELOG.md)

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

The bundled weights are the 30-patient models from seed 0. On AMOS they score 0.913 (this model) and 0.827 (baseline); see the reproducible benchmark below.

### Reproducible benchmark (bundled weights, AMOS)

`scripts/benchmark.py` recomputes every number in this table from the AMOS slices. The data is public but not bundled; the script takes a path to it. With `--check` it fails if Dice drifts from the reference values by more than ±0.002, so it doubles as a regression test for preprocessing and weights.

| Metric (34 patients, mean [95 % CI]) | This model | Baseline | Difference | Wilcoxon p | Patients better with ours |
|---|---|---|---|---|---|
| Dice ↑ (128 × 128, reference protocol) | **0.913** [0.898, 0.926] | 0.827 [0.768, 0.875] | +0.086 [+0.046, +0.135] | 1.5 × 10⁻⁷ | 30 / 34 |
| Dice ↑ (native resolution, as in the app) | **0.914** [0.899, 0.926] | 0.830 [0.770, 0.879] | +0.084 [+0.043, +0.134] | 2.8 × 10⁻⁶ | 28 / 34 |
| HD95 ↓ (px at 128 × 128) | **8.5** [6.6, 10.6] | 16.1 [11.8, 21.2] | −7.6 [−11.2, −4.3] | 1.2 × 10⁻⁴ | 27 / 34 |
| ASSD ↓ (px at 128 × 128) | **1.46** [1.25, 1.70] | 3.18 [2.26, 4.22] | −1.72 [−2.62, −0.95] | 1.0 × 10⁻⁶ | 30 / 34 |

![Per-patient Dice](docs/benchmark_dice.png)

The gain is concentrated where the baseline breaks down: on 7 patients the baseline is at or below 0.75 Dice (five of them near 0.5), while this model stays above 0.82 on all but one. Full table, per-patient values and the boundary-error figure: [`docs/benchmark.md`](docs/benchmark.md), [`docs/benchmark.json`](docs/benchmark.json).

```bash
python scripts/benchmark.py --amos path/to/amos_mri --out docs/ --check          # about 4 min on a 2-core CPU
python scripts/benchmark.py --amos path/to/amos_mri --out docs/ --check --tta    # + TTA calibration, about 35 min
```

*Protocol (identical to the original evaluation): bilinear resize to 128 × 128, per-slice min-max to [−1, 1], threshold 0.5; ground truth resized to 128 × 128 with nearest neighbour; per-patient Dice pools all of a patient's slices. HD95 / ASSD are 2D surface distances pooled per patient, with the image diagonal for slices where only one side has liver. CIs: 10,000 bootstrap resamples of patients, seed 0.*

### Baseline comparison

The baseline is the same U-Net and the same data, without synthetic MRI and GIN. These are AMOS slices; the dashed white line is the ground truth.

![Baseline comparison](docs/baseline_comparison.jpg)

### Failure cases

![Failure cases](docs/failure_cases.jpg)

- **AMOS 0544:** the liver is much brighter than in the T2 training scans. The model finds only its outer edge, and the confidence map shows the doubt.
- **AMOS 0556:** the vessels are bright, as in a contrast-enhanced scan. The model misses the back of the liver near the kidney, and the baseline does better on this slice.

**Limitations:** the model was trained on T2-weighted MRI only. It segments each axial slice on its own at 128 × 128; 3D information is used only in post-processing. Slices near the top and bottom of the liver are the hardest, and with thick slices (5–8 mm, common in abdominal MRI) the volume is a coarse estimate.

## 3D volumes and liver volumetry

Upload a `.nii` / `.nii.gz` file or a `.zip` of one DICOM series, in the app's **3D volume** tab or on the command line. The pipeline:

1. **Load and reorient.** NIfTI is read with nibabel. DICOM slices are grouped by series, sorted by their position along the slice normal, and turned into a voxel grid with an affine (LPS → RAS). The volume is then reordered, without resampling, into the radiological layout of the training slices: slices inferior → superior, rows anterior → posterior, columns patient right → left.
2. **Segment slice by slice** with exactly the 2D preprocessing (a test checks the batched volume path matches single-slice prediction to 1e-5).
3. **Clean up in 3D:** keep the largest 3D connected component, fill enclosed holes in 3D and in each axial slice.
4. **Measure:** liver volume = voxel count × voxel size (from the affine), in mL.
5. **Export:** the mask is written back as NIfTI on the **same voxel grid and affine as the input**, so it overlays correctly in 3D Slicer, ITK-SNAP or any viewer.

The app shows an axial slice slider, a coronal reformat drawn at true proportions, the volume readout, a download link for the mask, a warning if the scan looks flipped left-right, and (optionally) the TTA uncertainty and quality flag of each slice.

```bash
python scripts/segment_volume.py scan.nii.gz --out results/          # writes results/scan_liver.nii.gz
python scripts/segment_volume.py dicom_series.zip --json             # summary as JSON
```

```python
from liverseg import load_model
from liverseg.volume import load_volume, segment_volume, save_mask_nifti

vol = load_volume("scan.nii.gz")  # or a DICOM zip / folder
net = load_model("ours")
res = segment_volume(net, vol)
res.volume_ml, res.slices_with_liver  # liver volume in mL, slices that contain liver
res.possibly_flipped  # left-right orientation check
res = segment_volume(net, vol, uncertainty=True)  # + res.var and res.slice_flags (TTA, slower)
save_mask_nifti(res.mask, vol, "liver.nii.gz")
```

Checked by hand on two real T2 scans (a NIfTI stored in LPS order and a DICOM series): the liver lands on the image's left in both, and on the NIfTI case with a reference mask the volume came out at 1,529 mL against 1,493 mL for the ground truth. Those scans come from the training datasets, so this is an orientation check, not an accuracy result.

## Uncertainty and quality checks

Every prediction comes with a measure of how much to trust it.

**Test-time augmentation (TTA).** Each slice is also predicted under 7 small perturbations: gamma changes of the normalised intensities (0.8, 1.25), zooms of ±8 % about the centre, two combinations of both, and light Gaussian noise. Flips are not used, because the model never saw them in training. The predictions are mapped back to the original geometry, giving a per-pixel **mean probability** and **variance**. The mask itself still comes from the single un-augmented pass at threshold 0.5, so the Dice numbers above are unchanged. TTA costs about 0.25 s per slice on a 2-core CPU.

**Per-slice quality flags,** shown as coloured banners in the app:

| Flag | Level | Rule |
|---|---|---|
| Colour photo, blank, too small, too few grey levels | input error | image statistics of the upload |
| No dark background, mostly bright (e.g. inverted), no structure, pure noise | input error | statistics after the model's own preprocessing; bounds set on training-distribution MRI |
| No liver found | warning | empty mask |
| High uncertainty | warning | more than 75 % of the liver region is unstable (TTA std > 0.1 or mean probability in 0.2–0.8). The threshold is the 90th percentile on training-distribution MRI, fitted without labels (`scripts/fit_uncertainty_threshold.py`) |
| Scan flipped left-right (3D only) | warning | the mirrored volume gives ≥ 1.2× more liver than the volume as given |

**Measured on AMOS** (34 patients, 1,863 slices, unseen hospitals; calibration from `scripts/benchmark.py --tta`, flags from `scripts/evaluate_uncertainty.py`):

| | This model | Baseline |
|---|---|---|
| ECE, all pixels (single pass → TTA mean) | 0.007 → 0.007 | 0.013 → 0.012 |
| ECE, liver region (single pass → TTA mean) | 0.110 → 0.098 | 0.197 → 0.175 |
| Brier score, liver region (single pass → TTA mean) | 0.120 → 0.110 | 0.209 → 0.191 |
| AUROC: uncertainty score vs. bad slice (Dice < 0.8) | 0.89 | 0.90 |
| Slices flagged "high uncertainty" | 14.5 % | 23.1 % |
| Mean Dice of flagged / unflagged slices | 0.66 / 0.91 | 0.47 / 0.88 |
| Bad slices caught by the flag | 59 % | 68 % |

![Reliability diagram](docs/reliability.png)

*The liver region is every pixel where the predicted probability (for TTA, the single pass or the TTA mean) exceeds 0.01, or the ground truth is liver. Across all pixels ECE is tiny because almost all of the image is confidently background.*

- Two patterns show up. Liver that the model misses gets a near-zero probability (the left-most point of the single-pass curve: 62 % of the lowest-probability pixels in the region are liver for this model, 84 % for the baseline), so those errors are **confidently wrong**. In the boundary band (0.2–0.8) both models are **under-confident**: pixels are liver more often than predicted. TTA reduces the calibration error by 11 % but does not remove it. This model is clearly better calibrated than the baseline.
- The uncertainty score ranks bad slices well (AUROC ≈ 0.9), so the flag is a useful triage signal, not a guarantee: it misses about 4 in 10 bad slices.
- **Input checks:** 0 false alarms on the 1,863 AMOS slices and on 1,122 training-distribution T2 slices; they catch colour images, blank images, masks, inverted contrast, noise and gradients (unit-tested).
- **What they do not catch:** CT and T1 MRI slices have MRI-like image statistics, so the input checks do not detect them (none of 500 LiTS CT slices or 82 T1 slices trips an input check, and only 15 % of CT and 4 % of T1 slices get any flag, against 10 % for training-distribution T2). Treat the model as T2-only, whatever the flags say.
- **Flipped inputs:** on single slices a mirror test was unreliable, but 74 % of mirrored AMOS slices still get a flag (mostly high uncertainty). For volumes the check is per scan: on the 34 AMOS patients the mirrored/original liver ratio is 0.13–0.73 as given and 1.4–7.7 when flipped, so the 1.2 threshold separates them all.

## Quick start

```bash
git clone https://github.com/mRqube/liver-mri-segmentation.git
cd liver-mri-segmentation
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements.txt
python app.py                                          # open http://127.0.0.1:7860
```

No GPU is needed: one slice takes about 40 ms on a 2-core CPU (see [CPU latency](#cpu-latency)).

### Command line

```bash
python scripts/predict.py examples/ --out results/              # a whole folder
python scripts/predict.py my_slice.dcm --model baseline        # one DICOM, baseline model
```

For each image this writes `_mask.png`, `_overlay.png` and `_confidence.png`.

### Python

```python
from liverseg import load_image, load_model, predict

net = load_model("ours")  # or "baseline"
pred = predict(net, load_image("examples/amos_0591_s044.png"))
pred.mask  # boolean liver mask at the input size
pred.prob  # probability map, 0..1
pred.area_percent, pred.mean_confidence, pred.uncertain_percent

from liverseg.uncertainty import tta_predict
from liverseg.quality import assess

img = load_image("examples/amos_0544_s040.png")
tta = tta_predict(net, img)  # tta.prob (same as predict), tta.mean, tta.var, tta.std
[f.message for f in assess(img, tta)]  # ['High uncertainty: 97% of the liver region ...']
```

### Docker

```bash
docker compose up --build        # API on :8000 (docs at /docs) + UI on :7860 that calls the API
docker build -t liver-mri . && docker run -p 7860:7860 liver-mri   # single container, as on Hugging Face
```

## Production serving

A **FastAPI** service (`liverseg/api.py`) serves both models through **onnxruntime**, with no PyTorch in the serving image.

| Endpoint | What it does |
|---|---|
| `POST /segment` | One 2D slice (PNG, JPG, BMP, TIFF, DICOM) → liver area, mean confidence, TTA uncertainty, quality flags, mask PNG; optional probability and uncertainty maps |
| `POST /segment-volume` | NIfTI or a zip of one DICOM series → liver volume in mL, slices with liver, orientation check, per-slice flags, mask as NIfTI on the input's grid (in the JSON, or `?format=nifti` for the file itself) |
| `GET /health` | Liveness, backend and precision |
| `GET /model-info` | Architecture, expected input, preprocessing, AMOS metrics, out-of-scope uses, licences, disclaimer |

```bash
uvicorn liverseg.api:app --port 8000                       # interactive docs: http://localhost:8000/docs
curl -F file=@examples/amos_0591_s044.png "localhost:8000/segment?return_mask=false"
curl -F file=@scan.nii.gz "localhost:8000/segment-volume?format=nifti" -o liver_mask.nii.gz -D - | grep X-Liver-Volume
```

- **Typed contract:** Pydantic request and response schemas, so the OpenAPI docs at `/docs` are complete and every response field is described.
- **No storage of uploads:** files are parsed in memory (the multipart spool limit is raised so nothing goes to a temp file), never logged (uvicorn runs with `--no-access-log`), and dropped after the response; responses carry `Cache-Control: no-store`. In docker-compose the API container is read-only.
- **Size limits:** 20 MB per slice and 300 MB per volume by default, enforced by an ASGI middleware both on `Content-Length` and while streaming (413). Gzip and zip uploads are capped when unpacked.
- **Errors:** 400 for unreadable files, 413 for oversized ones, 422 for bad parameters. An input that does not look like MRI still gets a prediction, with an `error`-level flag.
- **Docker:** `docker/api.Dockerfile` exports the fp32 ONNX models from the `.pt` weights in a build stage, then ships only onnxruntime (its Python dependencies take about 0.5 GB). `docker-compose.yml` runs the API and a Gradio UI that calls it (`LIVERSEG_API_URL`). Neither container contains PyTorch. The single-file Hugging Face Space keeps running the models in-process.

### ONNX export and INT8

```bash
python scripts/export_onnx.py                  # weights/onnx/{ours,baseline}.onnx, checked against PyTorch
LIVERSEG_PRECISION=int8 uvicorn liverseg.api:app   # serve the static INT8 models instead
```

- **fp32 ONNX matches PyTorch:** identical masks except pixels sitting within 10⁻³ of the 0.5 threshold, mean difference < 10⁻⁵, maximum < 10⁻³ (tested on all six examples for both models). A strict 10⁻⁴ maximum is not attainable: against a float64 reference, PyTorch's own fp32 CPU kernels are off by up to 8.6 × 10⁻⁴ on AMOS slices while onnxruntime is off by at most 1.8 × 10⁻⁴, so the gap is PyTorch rounding, not an export error. AMOS Dice is identical (0.9134).
- **Static INT8** (QDQ, per-channel int8 weights, uint8 activations calibrated on 64 training-distribution MRI slices, first and last convolutions in fp32): 4× smaller and about 1.8× faster than fp32 ONNX. Across five calibration draws its AMOS Dice ranged from 0.908 to 0.915 (fp32: 0.913); the committed files score 0.914 (ours) and 0.835 (baseline). These two 5 MB files are committed because calibration needs training data that is not in the repository.
- **Dynamic INT8** (`quantize_dynamic`, what is usually tried first) is **5–6× slower** than fp32 on this CPU, because it turns every convolution into `ConvInteger`, which onnxruntime runs on a slow path. It is measured below but not offered for serving.

### CPU latency

Intel Xeon @ 2.30 GHz, **2 cores** (the size of a free Hugging Face CPU Space). Medians after warm-up; `scripts/benchmark_latency.py` runs each backend in its own process. Full table: [`docs/latency.md`](docs/latency.md).

| Backend | 1 slice | Batch of 16 (per slice) | Slice + TTA | 40-slice volume (256²) | Model size | AMOS Dice |
|---|---|---|---|---|---|---|
| PyTorch fp32 | 39 ms | 34 ms | 262 ms | 3.0 s | 19.6 MB | 0.9134 |
| ONNX fp32 | 51 ms | 56 ms | 434 ms | 4.6 s | 19.6 MB | 0.9134 |
| **ONNX INT8 static** | **29 ms** | **33 ms** | 250 ms | **2.8 s** | **5.1 MB** | 0.9137 |
| ONNX INT8 dynamic | 240 ms | 256 ms | 2,001 ms | 20.6 s | 5.0 MB | 0.9136 |

API end to end (`POST /segment`, PNG upload to JSON, fp32 ONNX): **58 ms** per slice, 441 ms with TTA uncertainty.

On this 2-core machine, onnxruntime fp32 is about 25 % *slower* than PyTorch 2.15 (an opset-18 export gave the same graph and speed). The case for ONNX here is a serving image without PyTorch and the INT8 speed-up, not fp32 speed.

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
  volume.py               NIfTI / DICOM-series loading, reorientation, 3D segmentation, volumetry
  uncertainty.py          test-time augmentation: mean probability and per-pixel variance
  quality.py              per-slice input and prediction quality flags
  metrics.py              calibration (reliability, ECE, Brier), ROC AUC, surface distances, statistics
  visualize.py            mask, confidence, uncertainty and coronal overlays
  onnx_backend.py         ONNX export, INT8 quantisation, onnxruntime backend (no torch needed)
  api.py                  FastAPI service: /segment, /segment-volume, /health, /model-info
  backends.py             in-process or HTTP-API backend for the Gradio UI
scripts/predict.py        command-line batch prediction (2D images)
scripts/segment_volume.py command-line 3D segmentation + liver volume
scripts/benchmark.py      reproducible AMOS benchmark: Dice, HD95, ASSD, CIs, Wilcoxon, calibration
scripts/evaluate_uncertainty.py   TTA and quality-flag evaluation on AMOS (data not included)
scripts/fit_uncertainty_threshold.py   label-free threshold for the uncertainty flag
scripts/export_onnx.py    ONNX export (fp32), static / dynamic INT8
scripts/benchmark_latency.py   CPU latency of every backend + INT8 accuracy
tests/                    pytest: Dice regression on the examples, orientation round-trips,
                          synthetic DICOM series, sphere volumetry, 3D post-processing,
                          TTA geometry, quality flags, calibration metrics, surface distances,
                          bootstrap / Wilcoxon, benchmark script end to end, ONNX vs PyTorch,
                          API endpoints and limits, UI backends (in-process vs API)
weights/                  two trained models (about 19.6 MB each) + licence; onnx/: static INT8 models
examples/                 6 AMOS slices with ground-truth masks + licence
docs/                     ARCHITECTURE.md, benchmark and latency results, figures used in this README
.github/workflows/        CI (lint + tests) and automatic deploy to Hugging Face
Dockerfile                single container (Gradio + PyTorch), as on Hugging Face
docker/                   api.Dockerfile (onnxruntime, no torch), ui.Dockerfile (calls the API)
docker-compose.yml        API + UI
web/                      in-browser demo (ONNX Runtime Web) for the static Hugging Face Space
deploy/                   Space header and build script
pyproject.toml            package metadata, pytest, coverage and mypy settings
ruff.toml, .pre-commit-config.yaml   lint / format rules and commit hooks
MODEL_CARD.md             intended use, data, metrics, failure modes, licences
CHANGELOG.md              release notes
.github/                  CI, Hugging Face deploy, issue and pull-request templates
```

## Testing and development

```bash
pip install -r requirements-dev.txt mypy
pre-commit install                       # ruff, ruff-format and file checks on every commit
ruff check . && ruff format --check . && mypy
pytest --cov                             # 92 % coverage; CI fails below 80 %
```

CI runs lint, mypy and the tests on Python 3.10 and 3.12; the coverage badge is published from CI to the `badges` branch. Public code has type hints and docstrings (enforced by ruff's `ANN` and `D1` rules and checked with mypy). A pre-commit hook refuses scans and data archives (`.nii`, `.dcm`, `.npz`, `.zip`, ...), so patient data cannot be committed by accident.

The tests check that each bundled example keeps its Dice within ±0.01, so a change that breaks preprocessing is caught immediately. The 3D tests round-trip volumes through six voxel orientations, stack a shuffled synthetic DICOM series, and check the volume of a sphere against 4/3·π·r³ (within 1 %).

## Live demo: in-browser on a free static Space

Hugging Face now requires a paid plan for Gradio and Docker Spaces on CPU, while static Spaces stay free. The live demo is therefore a static page ([`web/`](web/README.md)) that runs the same fp32 ONNX model in the visitor's browser with ONNX Runtime Web (WebAssembly):

- a JavaScript port of the preprocessing, the 8-pass test-time augmentation (including the exact noise field the Python package draws) and the quality flags;
- checked against the Python package: preprocessing matches to 6 × 10⁻⁸, probabilities to 10⁻³, and the six AMOS examples give the same Dice and flags, also in headless Chrome;
- 2D slices (PNG / JPG), our model and the baseline, confidence and uncertainty maps; about 2 s for the 8-pass prediction on a 2-core machine. The INT8 model is not used in the browser because onnxruntime-web executes the quantised graph differently from the evaluated one.

## Deploying to Hugging Face Spaces

Every push to `main` that passes the tests is deployed automatically by `.github/workflows/deploy-hf.yml`, which exports the fp32 ONNX models and builds the static site with `deploy/build_space.sh`. Set it up once:

1. Create a Hugging Face **access token** with write permission.
2. In this GitHub repository, open **Settings → Secrets and variables → Actions**:
   - add the secret `HF_TOKEN` (your token);
   - add the variable `HF_SPACE` (`mRqube/liver-mri-segmentation`).
3. Push, or run the workflow by hand from the **Actions** tab.

The workflow creates the static Space if it doesn't exist; static Spaces are free.

## Tech stack

PyTorch · ONNX · onnxruntime (INT8) · ONNX Runtime Web · FastAPI · Pydantic · OpenCV · NumPy · SciPy · nibabel · pydicom · Gradio · pytest · ruff · mypy · pre-commit · GitHub Actions · Docker · Hugging Face Spaces

## Data and licences

- **Code:** MIT (see `LICENSE`).
- **Model weights:** CC BY-NC-SA 4.0, non-commercial only. They were trained on LiTS, CHAOS and CirrMRI600+, whose terms restrict commercial use. See `weights/LICENSE.md`.
- **Example images:** AMOS22 (Ji et al., NeurIPS 2022), CC BY 4.0. See `examples/LICENSE.md`.

## Author

**Md Rageb Rownok**, CSE (AI/ML), Daffodil International University, Bangladesh. This project builds on my undergraduate thesis research, done with Amirul Islam.
