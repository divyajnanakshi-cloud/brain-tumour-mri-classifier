from pathlib import Path

import numpy as np
import pytest

from training.preprocessing import crop_brain_region, split_counts, split_files


def test_crop_brain_region_finds_bright_blob():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[50:150, 60:140] = 200  # bright "brain" on a black background
    cropped = crop_brain_region(img)
    h, w = cropped.shape[:2]
    assert 90 <= h <= 110 and 70 <= w <= 90
    assert cropped.mean() > 150


def test_crop_brain_region_blank_image_unchanged():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    assert crop_brain_region(img).shape == img.shape


def test_split_counts_sum_and_ratio():
    assert split_counts(1085) == (761, 162, 162)
    assert sum(split_counts(7)) == 7
    with pytest.raises(ValueError):
        split_counts(10, (0.5, 0.5, 0.5))


def test_split_files_deterministic_and_disjoint():
    files = [Path(f"img_{i}.jpg") for i in range(100)]
    a = split_files(files, seed=1)
    b = split_files(files, seed=1)
    assert a == b
    assert [len(a[k]) for k in ("train", "test", "valid")] == [70, 15, 15]
    all_files = a["train"] + a["test"] + a["valid"]
    assert sorted(all_files) == sorted(files)
