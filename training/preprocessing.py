"""Data preparation used to train the model (ported from notebooks/brain_tumour.ipynb).

Pipeline: offline augmentation to balance the classes -> crop each MRI to the
brain region -> split into train / test / valid folders per class.
"""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    """Sorted list of image files in ``folder``."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def crop_brain_region(image: np.ndarray, threshold: int = 45) -> np.ndarray:
    """Crop an MRI slice to the bounding extremes of its largest contour (the skull/brain).

    Grayscale -> Gaussian blur -> binary threshold -> erode/dilate -> largest
    external contour -> crop to its extreme left/right/top/bottom points.
    Returns the image unchanged if no contour is found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    found = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]  # OpenCV 3 vs 4 return signature
    if not contours:
        return image
    c = max(contours, key=cv2.contourArea)

    left = c[c[:, :, 0].argmin()][0][0]
    right = c[c[:, :, 0].argmax()][0][0]
    top = c[c[:, :, 1].argmin()][0][1]
    bottom = c[c[:, :, 1].argmax()][0][1]
    cropped = image[top:bottom, left:right]
    return cropped if cropped.size else image


def split_counts(n: int, ratios: Sequence[float] = (0.7, 0.15, 0.15)) -> tuple[int, int, int]:
    """Number of files for (train, test, valid). Rounding remainder goes to train."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must be three non-negative numbers summing to 1")
    n_test = int(n * ratios[1])
    n_valid = int(n * ratios[2])
    return n - n_test - n_valid, n_test, n_valid


def split_files(
    files: Sequence[Path],
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Shuffle ``files`` deterministically and split them into train/test/valid lists."""
    files = list(files)
    random.Random(seed).shuffle(files)
    n_train, n_test, _ = split_counts(len(files), ratios)
    return {
        "train": files[:n_train],
        "test": files[n_train : n_train + n_test],
        "valid": files[n_train + n_test :],
    }


def augment_folder(src_dir: str | Path, dst_dir: str | Path, n_generated_samples: int) -> None:
    """Write ``n_generated_samples + 1`` randomly augmented copies of every image in ``src_dir``.

    Same ImageDataGenerator settings as the notebook (rotation, shifts, shear,
    brightness, horizontal + vertical flips).
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    data_gen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        brightness_range=(0.3, 1.0),
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode="nearest",
    )
    os.makedirs(dst_dir, exist_ok=True)
    for path in list_images(src_dir):
        image = cv2.imread(str(path))
        if image is None:
            continue
        batch = image.reshape((1,) + image.shape)
        for i, _ in enumerate(
            data_gen.flow(x=batch, batch_size=1, save_to_dir=str(dst_dir),
                          save_prefix="aug_" + path.stem, save_format="jpg")
        ):
            if i >= n_generated_samples:
                break


def crop_folder_in_place(folder: str | Path) -> None:
    """Apply :func:`crop_brain_region` to every image in ``folder``, overwriting it."""
    for path in list_images(folder):
        image = cv2.imread(str(path))
        if image is not None:
            cv2.imwrite(str(path), crop_brain_region(image))


def copy_split(split: dict[str, list[Path]], out_dir: str | Path, class_name: str) -> None:
    """Copy split files into ``out_dir/<train|test|valid>/<class_name>/``."""
    for subset, paths in split.items():
        target = Path(out_dir) / subset / class_name
        target.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copyfile(p, target / p.name)
