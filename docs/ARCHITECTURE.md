# Architecture, method and limitations

This page explains how the system is put together, how the model was trained, and where it stops working. For results
see the [README](../README.md); for intended use and failure modes see the [model card](../MODEL_CARD.md).

## System

```mermaid
flowchart LR
    subgraph IN["Input"]
        A1["2D slice<br/>PNG, JPG, TIFF, DICOM"]
        A2["3D volume<br/>NIfTI or DICOM-series zip"]
    end

    subgraph LIB["liverseg package"]
        L1["Load and reorient<br/>radiological layout, no resampling"]
        L2["Preprocess<br/>resize to 128 x 128, min-max to -1..1"]
        L3{"Backend"}
        L4["PyTorch U-Net"]
        L5["onnxruntime<br/>fp32 or static INT8"]
        L6["Probability, mask at 0.5"]
        L7["TTA uncertainty<br/>gamma, zoom, noise"]
        L8["Quality flags<br/>input checks, uncertainty, flip"]
        L9["3D clean-up and volume in mL"]
    end

    subgraph OUT["Output"]
        O1["Mask, maps, flags"]
        O2["NIfTI mask on the input grid"]
    end

    A1 --> L1
    A2 --> L1
    L1 --> L2 --> L3
    L3 --> L4
    L3 --> L5
    L4 --> L6
    L5 --> L6
    L6 --> L7 --> L8 --> O1
    L6 --> L9 --> O2
```

Every prediction path goes through one function, `liverseg.inference.forward_probs`, which accepts either a PyTorch
model or an onnxruntime session. Preprocessing and post-processing are therefore identical for both backends, and
PyTorch is imported only when the PyTorch backend is used.

### Deployment

```mermaid
flowchart LR
    U(("User"))

    subgraph HF["Hugging Face Space, single container"]
        G1["Gradio app.py<br/>LocalBackend"] --> P1["PyTorch models"]
    end

    subgraph DC["docker compose"]
        G2["Gradio UI container<br/>ApiBackend, no model code"] -- "HTTP" --> API["FastAPI container<br/>onnxruntime, no PyTorch, read-only"]
    end

    C(["curl or another service"])

    U --> G1
    U --> G2
    C -- "POST /segment<br/>POST /segment-volume" --> API
```

| Component | Module | Notes |
|---|---|---|
| Model | `liverseg/model.py` | 2D U-Net, 4.9 M parameters |
| Inference | `liverseg/inference.py` | image loading, preprocessing, `forward_probs`, `predict` |
| Volumes | `liverseg/volume.py` | NIfTI / DICOM loading (files or bytes), orientation, batched slices, clean-up, mL, flip check |
| Uncertainty | `liverseg/uncertainty.py` | 8-variant TTA mapped back to the input geometry |
| Quality | `liverseg/quality.py` | input statistics checks and prediction flags |
| Metrics | `liverseg/metrics.py` | pooled Dice, HD95, ASSD, reliability / ECE, bootstrap, Wilcoxon |
| ONNX | `liverseg/onnx_backend.py` | export, static / dynamic INT8, `OnnxModel` |
| API | `liverseg/api.py` | FastAPI, Pydantic schemas, size limits, in-memory uploads |
| UI backends | `liverseg/backends.py` | `LocalBackend` (in-process) or `ApiBackend` (HTTP) for the same Gradio UI |

### Orientation

Volumes are converted to the layout of the 2D training slices without resampling: slices go inferior to superior, rows
anterior to posterior, and columns from the patient's right to left, so the liver is on the image's left. DICOM series
are stacked by position along the slice normal and turned into a NIfTI-style RAS affine. `to_display` and
`from_display` are exact inverses (tested for six voxel orderings), so the mask is written back on the input's own
grid and affine.

## Method: synthetic MRI + GIN

The problem: hospitals have many liver outlines on CT and very few on MRI. A U-Net trained on CT alone reaches a Dice of
about 0.08 on MRI. The goal is a good MRI segmenter from a handful of labelled MRI patients, plus plenty of labelled CT.

```mermaid
flowchart TB
    subgraph CT["Labelled CT, LiTS"]
        C1["CT slice"]
        C2["CT liver mask"]
    end

    subgraph MRI["30 labelled MRI patients"]
        M1["MRI slice"]
        M2["MRI liver mask"]
    end

    G["GIN: random shallow conv net,<br/>new for every CT image"]
    E["Canny edges of the CT slice"]
    D["Conditional diffusion model<br/>trained on the 30 MRI patients only<br/>condition = liver mask + Canny edges"]
    S["Synthetic MRI slice<br/>with the exact CT mask as label"]
    B["Training batch of 32:<br/>16 CT with GIN + 8 real MRI + 8 synthetic MRI"]
    N["2D U-Net<br/>BCE + Dice loss, 100 epochs, EMA"]

    C1 --> G --> B
    C1 --> E --> D
    C2 --> D
    M1 --> D
    M2 --> D
    D --> S --> B
    M1 --> B
    B --> N
```

### Synthetic MRI from CT labels

A conditional denoising diffusion model (a U-Net with time embedding, 6.6 M parameters) learns to draw an MRI slice
given two condition maps: the **liver mask** and a **Canny edge map** of the slice. It is trained only on the labelled
MRI patients of the subset (here 30), with a cosine noise schedule over 1,000 steps. For 15 % of training samples the
whole condition is blanked, which allows classifier-free guidance at sampling time.

To make training data, the generator is fed **CT** liver masks and CT edge maps (Canny after a light blur, thresholds
40 / 120 on the 0–255 slice) and sampled with 50 DDIM steps at guidance 3.0. The output looks like MRI but keeps the CT
anatomy, so the CT mask is an exact label for it. The edges carry the layout of the surrounding organs; the mask fixes
the liver outline. No extra labels are used: the generator sees only the same few MRI patients as the segmenter.

### GIN on CT

Global Intensity Non-linear augmentation (GIN; Ouyang et al., 2022) passes each CT slice through a freshly drawn random
shallow convolutional network: 4 layers, 1×1 or 3×3 kernels with random weights, leaky ReLU, and a random blend with
the original image. The result keeps the shape of every structure but has a new, random intensity mapping, so the
network cannot rely on CT intensities and has to learn the liver's shape and context. It is applied to the CT part of
each batch only; real and synthetic MRI are left as they are.

### Why both

Synthetic MRI moves the CT data toward MRI appearance; GIN stops the network from depending on any particular
appearance. On the held-out MRI from the training hospitals the gain over the real CT + real MRI baseline is largest
with 5 labelled patients (+0.068 Dice) and close to zero with 30. On unseen hospitals (AMOS) the combination stays above
0.91 Dice with as few as 5 labelled patients, 0.08–0.10 above the baseline: the main benefit is robustness to new
scanners and protocols rather than accuracy where labelled data already exists.

## Limitations

- **T2-weighted, axial, adult abdominal MRI only.** CT and T1 slices are not reliably detected by the input checks.
- **2D model.** Each slice is segmented on its own at 128 × 128; 3D context only enters through clean-up. Thick slices
  make the volume in mL a coarse estimate.
- **Hard cases:** liver dome and tip, unusual T2 contrast, bright vessels as in contrast-enhanced scans (see the
  [failure cases](../README.md#failure-cases)).
- **Calibration:** missed liver gets near-zero probability, so a confident prediction can still be wrong; the
  boundary band is under-confident.
- **Uncertainty flag is triage, not a guarantee:** it catches 59 % of slices with Dice below 0.8.
- **Evaluation scope:** one external dataset (34 patients) and no per-patient demographics, so performance across
  age, sex, scanners and pathologies is unknown.
- **Weights are non-commercial** (CC BY-NC-SA 4.0), because of the training data's terms.
- **Not a medical device.** Not clinically validated; not for diagnosis or treatment.
