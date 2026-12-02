"""MRI preprocessing, tumour classification and Grad-CAM visualisation.

TensorFlow is imported lazily so the web app (and the unit tests) can start
without the 160 MB model or a TensorFlow install.
"""
from __future__ import annotations

import base64
import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

IMG_SIZE: tuple[int, int] = (240, 240)  # (height, width) used during training
CLASS_MAP: dict[int, str] = {0: "nontumorous", 1: "tumorous"}  # from flow_from_directory


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained Keras model file is missing."""


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded as an image."""


@dataclass
class Prediction:
    label: str
    confidence: float
    heatmap_jpeg_b64: Optional[str] = None


def preprocess_image_bytes(data: bytes, size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Decode image bytes into a ``(1, H, W, 3)`` float32 RGB batch scaled to [0, 1].

    Matches ``keras.preprocessing.image.load_img(target_size=...)`` (RGB, nearest
    resampling) followed by ``/ 255.0`` as used when the model was trained.
    """
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - PIL raises several error types
        raise InvalidImageError("Uploaded file is not a readable image") from exc
    img = img.resize((size[1], size[0]), Image.NEAREST)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def decode_bgr(data: bytes, size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Decode image bytes with OpenCV into a BGR uint8 image resized to ``size``."""
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImageError("Uploaded file is not a readable image")
    return cv2.resize(img, (size[1], size[0]))


def decode_prediction(probs: np.ndarray, class_map: dict[int, str] = CLASS_MAP) -> tuple[str, float]:
    """Return ``(label, confidence)`` for a softmax probability vector."""
    probs = np.asarray(probs).reshape(-1)
    idx = int(np.argmax(probs))
    return class_map[idx], float(probs[idx])


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """ReLU the raw Grad-CAM map and scale it to [0, 1] (all-zero maps stay zero)."""
    heatmap = np.maximum(np.asarray(heatmap, dtype=np.float32), 0)
    peak = float(np.max(heatmap)) if heatmap.size else 0.0
    return heatmap / peak if peak != 0 else heatmap


def overlay_heatmap(original_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Colour a [0, 1] heatmap with the JET colormap and blend it over the original image."""
    import cv2

    h, w = original_bgr.shape[:2]
    heatmap = cv2.resize(heatmap.astype(np.float32), (w, h))
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    return cv2.addWeighted(original_bgr, 1 - alpha, colored, alpha, 0)


def encode_jpeg_b64(img_bgr: np.ndarray) -> str:
    """Encode a BGR image as a base64 JPEG string for embedding in JSON."""
    import cv2

    ok, buffer = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise ValueError("Could not encode image")
    return base64.b64encode(buffer).decode("utf-8")


def find_last_conv_layer(model: Any) -> Optional[str]:
    """Name of the last ``Conv2D`` layer in the model (``block5_conv4`` for VGG19)."""
    import tensorflow as tf

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def gradcam_heatmap(model: Any, img_batch: np.ndarray, last_conv_layer: str) -> np.ndarray:
    """Compute a normalised Grad-CAM heatmap for the predicted class."""
    import tensorflow as tf

    grad_model = tf.keras.models.Model(
        model.inputs, [model.get_layer(last_conv_layer).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)
        class_channel = predictions[:, int(np.argmax(predictions[0]))]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    return normalize_heatmap(tf.squeeze(heatmap).numpy())


class TumorClassifier:
    """Loads the fine-tuned VGG19 model on first use and runs prediction + Grad-CAM."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._model = None
        self._last_conv: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if not Path(self.model_path).is_file():
                        raise ModelNotFoundError(
                            f"Model file not found at {self.model_path}. Download final_model.keras "
                            "from the GitHub Releases page and set MODEL_PATH."
                        )
                    from tensorflow.keras.models import load_model

                    self._model = load_model(self.model_path)
                    self._last_conv = find_last_conv_layer(self._model)
        return self._model

    def predict(self, data: bytes, with_heatmap: bool = True) -> Prediction:
        """Classify raw image bytes and optionally attach a Grad-CAM overlay."""
        batch = preprocess_image_bytes(data)
        original = decode_bgr(data)
        model = self.model
        label, confidence = decode_prediction(model.predict(batch, verbose=0)[0])
        heatmap_b64 = None
        if with_heatmap and self._last_conv:
            heatmap = gradcam_heatmap(model, batch, self._last_conv)
            heatmap_b64 = encode_jpeg_b64(overlay_heatmap(original, heatmap))
        return Prediction(label=label, confidence=confidence, heatmap_jpeg_b64=heatmap_b64)
