"""Liver segmentation on abdominal MRI with a 2D U-Net trained mostly on CT."""

from .inference import Prediction, dice, load_image, load_model, predict, preprocess

__all__ = ["Prediction", "dice", "load_image", "load_model", "predict", "preprocess"]
__version__ = "1.0.0"
