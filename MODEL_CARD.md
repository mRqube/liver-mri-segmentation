# Model card: liver segmentation on abdominal MRI

> **Not a medical device.** This is research and portfolio software. It is not clinically validated, has no
> regulatory clearance, and must not be used for diagnosis, treatment, surgical planning or any other clinical
> decision.

## Model details

| | |
|---|---|
| Developer | Md Rageb Rownok (Daffodil International University, Bangladesh). Builds on undergraduate thesis research done with Amirul Islam. |
| Version | 1.1.0 (weights unchanged since 1.0.0) |
| Type | 2D semantic segmentation (liver vs. background), one axial slice at a time |
| Architecture | U-Net, 5 levels, channels (32, 64, 128, 256, 256), GroupNorm(8), SiLU, bilinear upsampling; 4.9 M parameters; 1 input channel, 1 logit output |
| Input | One slice, bilinear resize to 128 × 128, per-slice min-max scaling to [−1, 1] |
| Output | Liver probability per pixel; mask = probability > 0.5; resized back to the input size |
| Bundled models | `ours`: real CT with GIN + 30 labelled MRI patients + synthetic MRI (`weights/ours_ctmrisyngin_p30_seed0.pt`). `baseline`: the same network and data without synthetic MRI and GIN (`weights/baseline_ctmri_p30_seed0.pt`). Both are the final EMA weights after 100 epochs, training seed 0. |
| Formats | PyTorch `state_dict` (fp32); ONNX fp32 (built with `scripts/export_onnx.py`); ONNX static INT8 (committed) |
| Licence | Code: MIT. Weights and every file derived from them: **CC BY-NC-SA 4.0, non-commercial** (the training data's terms restrict commercial use). |

## Intended use

- Research and teaching on label-efficient domain adaptation from CT to MRI.
- Prototyping and benchmarking liver segmentation or volumetry pipelines on **axial T2-weighted abdominal MRI**.
- Demonstrating engineering practice: reproducible evaluation, uncertainty, serving.

Intended users are researchers, students and engineers who can check its output against the image.

## Out-of-scope uses

- Any clinical use: diagnosis, treatment or surgical planning, liver volumetry for transplant or resection decisions.
- **CT, T1-weighted, contrast-enhanced or diffusion MRI**, non-axial planes, and slices away from the liver. The model
  was never trained on these; the input checks cannot reliably detect CT or T1 (see *Failure modes*).
- Segmentation of liver lesions, vessels or other organs.
- Paediatric scans (not represented in training or evaluation).
- Commercial use of the weights.

## Training data

| Source | Modality | Used as |
|---|---|---|
| LiTS | CT, 13,694 training slices | labelled CT; GIN augmentation in `ours` |
| CHAOS and CirrMRI600+ | T2-weighted MRI | **30 labelled patients (667 slices)**, a fixed nested subset of the training split (seed 2026) |
| Synthetic MRI | generated | MRI-looking slices made from CT liver masks and CT edge maps by a diffusion model trained only on the same 30 patients |

Each training batch of 32 slices held 16 real CT (with GIN), 8 real MRI and 8 synthetic MRI. Loss: binary cross-entropy +
soft Dice. AdamW (learning rate 5 × 10⁻⁴, weight decay 10⁻⁴), 2 warm-up epochs then cosine decay, 100 epochs, EMA of the
weights (decay 0.999). Geometric augmentation: rotation ±15°, zoom ±15 %, shift up to 8 % of the image, plus mild gamma, contrast,
brightness and noise changes; no
flips. The method is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#method-synthetic-mri--gin).

The model has never seen AMOS, the external test set.

## Evaluation

**External test: AMOS22 MRI**, 34 patients, 1,863 axial slices from hospitals not used for training, model selection or
tuning. Reproduce with `python scripts/benchmark.py --amos <folder> --check`.

| Metric (mean over patients, 95 % bootstrap CI) | `ours` | `baseline` |
|---|---|---|
| Dice ↑ | **0.913** [0.898, 0.926] | 0.827 [0.768, 0.875] |
| HD95 ↓ (pixels at 128 × 128) | **8.5** [6.6, 10.6] | 16.1 [11.8, 21.2] |
| ASSD ↓ (pixels at 128 × 128) | **1.46** [1.25, 1.70] | 3.18 [2.26, 4.22] |
| ECE in the liver region ↓ (single pass → TTA mean) | 0.110 → 0.098 | 0.197 → 0.175 |

Paired difference in Dice: +0.086 [+0.046, +0.135], Wilcoxon p = 1.5 × 10⁻⁷; `ours` is better on 30 of 34 patients.

**Label efficiency** (mean of 3 training seeds, per-patient Dice, held-out MRI of 46 patients / AMOS):

| Labelled MRI patients | Baseline | `ours` |
|---|---|---|
| 5 | 0.808 / 0.815 | 0.876 / 0.911 |
| 15 | 0.884 / 0.823 | 0.907 / 0.917 |
| 30 | 0.910 / 0.837 | 0.918 / 0.917 |

The largest gain is on unseen hospitals (+0.08 to +0.10 Dice). Within the training hospitals the gain is +0.068 with
5 patients and close to zero with 30.

**INT8 (ONNX, static):** AMOS Dice 0.908–0.915 across five calibration draws (fp32: 0.913); the committed file scores
0.914. About 1.8× faster than fp32 ONNX on a 2-core CPU.

## Uncertainty and quality checks

- Test-time augmentation (gamma, ±8 % zoom, noise; no flips) gives a per-pixel variance map. Its summary score
  separates bad slices (Dice < 0.8) from good ones with AUROC 0.89 on AMOS.
- The "high uncertainty" flag (threshold set without labels on training-distribution MRI) fires on 14.5 % of AMOS
  slices; flagged slices average Dice 0.66, unflagged 0.91. It catches 59 % of bad slices.
- Input checks catch colour images, blank images, masks, inverted contrast and noise, with no false alarms on 1,863
  AMOS and 1,122 training-distribution slices.
- For volumes, a left-right flip check (mirrored scan explains ≥ 1.2× more liver) separates all 34 AMOS patients from
  their flipped copies.

## Failure modes and limitations

- **Unusual T2 contrast:** when the liver is much brighter than in the training scans (AMOS 0544), the model finds only
  its outer edge (Dice 0.33 on the bundled example). The uncertainty flag fires.
- **Bright vessels, as in contrast-enhanced scans** (AMOS 0556): the posterior liver near the kidney is missed; here the
  baseline does better.
- **Top and bottom of the liver:** small cross-sections are the hardest slices and the most often flagged.
- **Confidently wrong misses:** liver that the model misses gets a near-zero probability (in the lowest-probability bin
  of the liver region, 62 % of pixels are liver). Low uncertainty does not guarantee a correct mask.
- **2D only:** each slice is segmented independently; 3D information is used only for clean-up (largest component,
  hole filling). With 5–8 mm slices the volume in mL is a coarse estimate.
- **Wrong modality is not detected:** CT and T1 slices have MRI-like statistics; none of 500 CT or 82 T1 test slices
  tripped an input check, and only 15 % / 4 % received any flag.
- **Orientation:** inputs must be in radiological orientation. Flips are detected per volume, but only unreliably on a
  single slice.
- **One seed:** the bundled weights are seed 0; the label-efficiency table averages 3 seeds.

## Fairness and representativeness

The training and test data come from a small number of public datasets and hospitals. Age, sex, ethnicity, body
habitus, scanner vendor and field strength are not available per patient, so performance across these groups is
**unknown**. Liver disease is represented by the cirrhotic CirrMRI600+ cases; other pathologies (large tumours,
post-surgical livers) are not evaluated.

## Privacy

The repository contains only six public AMOS example slices (CC BY 4.0). The API and the app process uploads in memory,
do not log them and do not store them. Committed INT8 models hold weights and activation ranges only, no images.

## Licences of the components

- Code: MIT (`LICENSE`).
- Model weights and derived ONNX files: CC BY-NC-SA 4.0 (`weights/LICENSE.md`).
- Example images: AMOS22 (Ji et al., NeurIPS 2022), CC BY 4.0 (`examples/LICENSE.md`).
