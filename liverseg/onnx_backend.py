"""ONNX export and an onnxruntime backend that needs no PyTorch at serving time.

    python scripts/export_onnx.py                # writes weights/onnx/{ours,baseline}.onnx and *.int8.onnx

The exported graph takes ``image`` (N, 1, 128, 128) float32, already preprocessed exactly like the PyTorch
path, and returns ``logits`` (N, 1, 128, 128). Batch size is dynamic. The sigmoid is applied in NumPy so that
both backends share one post-processing path (``liverseg.inference.forward_probs``).

Two INT8 variants were measured (``scripts/benchmark_latency.py``):

* **static** (``{name}.int8.onnx``, the one offered for serving): QDQ format, per-channel int8 weights, uint8
  activations with min/max ranges calibrated on 64 training-distribution MRI slices; the first and last
  convolutions stay in fp32. About 1.8x faster than fp32 on CPU for -0.005 Dice on AMOS. Calibration needs
  training data that is not in the repository, so these two small files are committed.
* **dynamic** (``{name}.int8dyn.onnx``): onnxruntime ``quantize_dynamic``; needs no data, but turns every
  convolution into ConvInteger, which runs about 5x *slower* than fp32 on x86 CPUs. Kept only as a measured
  comparison.
"""

from __future__ import annotations

import os

import numpy as np

from .inference import IMG_SIZE, MODELS, ROOT

ONNX_DIR = os.environ.get("LIVERSEG_ONNX_DIR", os.path.join(ROOT, "weights", "onnx"))
OPSET = 17


PRECISIONS = {"fp32": "", "int8": ".int8", "int8dyn": ".int8dyn"}


def onnx_path(name: str, precision: str = "fp32", folder: str | None = None) -> str:
    """Path of a model file: weights/onnx/{name}{"", ".int8", ".int8dyn"}.onnx."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}; choose from {list(PRECISIONS)}")
    return os.path.join(folder or ONNX_DIR, f"{name}{PRECISIONS[precision]}.onnx")


def export_onnx(name: str, path: str | None = None) -> str:
    """Export a bundled PyTorch model to ONNX (needs torch). Returns the file path."""
    import torch

    from .inference import load_model

    path = path or onnx_path(name)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    net = load_model(name)
    dummy = torch.zeros(1, 1, IMG_SIZE, IMG_SIZE)
    try:  # the TorchScript exporter produced the measured models; the torch.export one gives the same graph
        torch.onnx.export(
            net,
            (dummy,),
            path,
            input_names=["image"],
            output_names=["logits"],
            opset_version=OPSET,
            dynamo=False,
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        )
    except Exception:  # noqa: BLE001 - legacy exporter removed in a future torch
        torch.onnx.export(
            net,
            (dummy,),
            path,
            input_names=["image"],
            output_names=["logits"],
            opset_version=18,
            dynamo=True,
            dynamic_shapes=({0: torch.export.Dim("batch", max=4096)},),
        )
    return path


def quantize_dynamic_int8(src: str, dst: str | None = None) -> str:
    """Dynamic INT8 quantisation (no data needed; slow for convolutions on CPU, see the module docstring)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst = dst or src.replace(".onnx", ".int8dyn.onnx")
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    return dst


def quantize_static_int8(src: str, calibration: np.ndarray, dst: str | None = None, batch: int = 8) -> str:
    """Static QDQ INT8 quantisation calibrated on ``calibration`` (N, 128, 128) preprocessed slices.

    Per-channel int8 weights, uint8 activations with min/max ranges; first and last Conv stay in fp32.
    """
    import tempfile

    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    dst = dst or src.replace(".onnx", ".int8.onnx")
    x = np.ascontiguousarray(calibration, np.float32)[:, None]

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.i = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self.i >= len(x):
                return None
            self.i += batch
            return {"image": x[self.i - batch : self.i]}

    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "pre.onnx")
        quant_pre_process(src, pre, skip_symbolic_shape=True)
        convs = [n.name for n in onnx.load(pre).graph.node if n.op_type == "Conv"]
        quantize_static(
            pre,
            dst,
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=[convs[0], convs[-1]],
        )
    return dst


class OnnxModel:
    """onnxruntime session with the same role as a PyTorch UNet in ``forward_probs``."""

    def __init__(self, path: str, threads: int | None = None) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.path = path
        self.session = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def logits(self, x: np.ndarray) -> np.ndarray:
        """``x``: (N, 128, 128) preprocessed slices -> logits (N, 128, 128)."""
        return self.session.run(None, {self.input_name: np.ascontiguousarray(x, np.float32)[:, None]})[0][:, 0]

    def probs(self, x: np.ndarray) -> np.ndarray:
        """``x``: (N, 128, 128) preprocessed slices -> liver probabilities (N, 128, 128)."""
        z = self.logits(x)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def load_onnx_model(
    name: str = "ours", precision: str = "fp32", folder: str | None = None, threads: int | None = None
) -> OnnxModel:
    """Load an exported model (``precision``: fp32, int8 or int8dyn)."""
    path = onnx_path(name, precision, folder)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run `python scripts/export_onnx.py` first")
    return OnnxModel(path, threads)
