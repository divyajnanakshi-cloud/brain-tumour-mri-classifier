import numpy as np
import pytest

from brain_app.inference import (
    IMG_SIZE,
    InvalidImageError,
    ModelNotFoundError,
    TumorClassifier,
    decode_bgr,
    decode_prediction,
    encode_jpeg_b64,
    normalize_heatmap,
    overlay_heatmap,
    preprocess_image_bytes,
)


def test_preprocess_shape_and_range(png_bytes):
    batch = preprocess_image_bytes(png_bytes)
    assert batch.shape == (1, *IMG_SIZE, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 1.0


def test_preprocess_rejects_non_image():
    with pytest.raises(InvalidImageError):
        preprocess_image_bytes(b"not an image")
    with pytest.raises(InvalidImageError):
        decode_bgr(b"not an image")


def test_decode_prediction():
    assert decode_prediction(np.array([0.2, 0.8])) == ("tumorous", pytest.approx(0.8))
    assert decode_prediction(np.array([[0.9, 0.1]]))[0] == "nontumorous"


def test_normalize_heatmap():
    out = normalize_heatmap(np.array([[-1.0, 0.0], [2.0, 4.0]]))
    assert out.max() == pytest.approx(1.0)
    assert out.min() == 0.0
    assert np.all(normalize_heatmap(np.zeros((3, 3))) == 0)


def test_overlay_and_encode(png_bytes):
    original = decode_bgr(png_bytes)
    assert original.shape == (*IMG_SIZE, 3)
    blended = overlay_heatmap(original, np.random.default_rng(1).random((15, 15)))
    assert blended.shape == original.shape and blended.dtype == np.uint8
    assert isinstance(encode_jpeg_b64(blended), str)


def test_missing_model_raises(tmp_path, png_bytes):
    clf = TumorClassifier(str(tmp_path / "nope.keras"))
    with pytest.raises(ModelNotFoundError):
        clf.predict(png_bytes)
