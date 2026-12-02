"""VGG19 transfer-learning model and two-phase training (ported from the notebook)."""
from __future__ import annotations

from typing import Any

IMG_SHAPE = (240, 240, 3)


def build_model(input_shape: tuple[int, int, int] = IMG_SHAPE, weights: str | None = "imagenet") -> Any:
    """Frozen ImageNet VGG19 backbone + GAP -> BN -> Dense(512) -> Dense(128) -> softmax(2)."""
    from tensorflow.keras.applications import VGG19
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    base = VGG19(input_shape=input_shape, include_top=False, weights=weights)
    for layer in base.layers:
        layer.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    output = Dense(2, activation="softmax")(x)
    return Model(inputs=base.input, outputs=output)


def callbacks(checkpoint_path: str) -> list:
    """EarlyStopping(val_loss, 5), best-val-accuracy checkpoint and ReduceLROnPlateau(0.3, 3)."""
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    return [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.3, min_lr=1e-6, verbose=1),
    ]


def unfreeze_last(model: Any, n_layers: int = 40) -> None:
    """Freeze everything, then make the last ``n_layers`` layers trainable for fine-tuning."""
    for layer in model.layers:
        layer.trainable = False
    for layer in model.layers[-n_layers:]:
        layer.trainable = True
