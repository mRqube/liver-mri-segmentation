# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [semantic versioning](https://semver.org/).
Model weights are unchanged in every release: the published numbers stay reproducible with `scripts/benchmark.py --check`.

## [1.1.0] - 2026-12-18

### Added

- **In-browser live demo** (`web/`): a static Hugging Face Space that runs the fp32 ONNX model in the visitor's browser
  with ONNX Runtime Web. JavaScript port of preprocessing, 8-pass TTA (with the Python package's exact noise field) and
  quality flags, checked against the Python package (`web/tools/`): the six examples give identical Dice and flags.
  Images never leave the device.
- `deploy/build_space.sh` builds the static site; the deploy workflow now publishes a static Space.

### Changed

- Hugging Face now requires a paid plan for Gradio Spaces on CPU, so the hosted demo moved from the Gradio app to the
  static page. The Gradio app (3D volumes, DICOM, API backend) is unchanged and runs locally or with docker-compose.

## [1.0.0] - 2026-12-17

### Added

- **3D volumes and liver volumetry.** NIfTI and DICOM-series input (zip or folder), reorientation to the radiological
  layout of the training slices without resampling, batched slice-wise segmentation, largest-3D-component and
  hole-filling clean-up, liver volume in mL, and a NIfTI mask written back on the input's grid and affine.
  New `scripts/segment_volume.py` CLI and a "3D volume" tab in the app with axial and coronal views.
- **Uncertainty and quality checks.** Test-time augmentation (gamma, ±8 % zoom, noise; no flips) with per-pixel mean
  and variance; per-slice flags for input errors (colour, blank, binary, no background, inverted, noise), empty masks
  and high uncertainty; a per-volume left-right flip check. Calibration measured on AMOS (reliability diagram, ECE, Brier).
- **Reproducible benchmark.** `scripts/benchmark.py`: per-patient Dice, HD95 and ASSD, bootstrap 95 % confidence
  intervals, Wilcoxon signed-rank test, calibration, markdown table and figures. `--check` reproduces 0.913 / 0.827
  Dice on AMOS within ±0.002.
- **Production serving.** FastAPI service (`/segment`, `/segment-volume`, `/health`, `/model-info`) with Pydantic
  schemas, in-memory uploads, streaming-aware size limits and `Cache-Control: no-store`. ONNX export, onnxruntime
  backend, static INT8 models (1.8× faster than fp32 ONNX on CPU), a CPU latency benchmark, a PyTorch-free API image
  and docker-compose (API + UI that calls it).
- **Quality and documentation.** Type hints and docstrings on all public code (ruff `D1` and `ANN` rules, mypy),
  pre-commit hooks (ruff, ruff-format, a guard against committing scans), 92 % test coverage with an 80 % floor in CI,
  CI on Python 3.10 and 3.12, coverage badge, `MODEL_CARD.md`, `docs/ARCHITECTURE.md`, issue and pull-request templates.

### Changed

- Prediction goes through one backend-agnostic function (`forward_probs`), and PyTorch is imported only when used.
- The app can run the models in-process (Hugging Face Space) or call the API (`LIVERSEG_API_URL`).
- Code formatted with ruff-format (line length 120).

### Fixed

- Clear errors instead of crashes for unreadable PNG responses and non-NIfTI files passed as NIfTI (found by mypy).

## [0.1.0] - 2026-12-16

### Added

- Initial demo: 2D U-Net liver segmenter for single MRI slices, Gradio app with confidence map and baseline comparison,
  command-line prediction, Dice regression tests on six AMOS examples, CI, Hugging Face deployment workflow, Docker.

[1.1.0]: https://github.com/mRqube/liver-mri-segmentation/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/mRqube/liver-mri-segmentation/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/mRqube/liver-mri-segmentation/releases/tag/v0.1.0
