"""Checks for pneuma_sandbox.shapes, the synthetic data for the 2D U-Net warm-up."""

import numpy as np
import pytest
import torch

from pneuma_sandbox.baselines import best_cutoff_dice, dice
from pneuma_sandbox.shapes import CONTRAST, SIZE, FreshShapesDataset, ShapesDataset


def stack(ds, n):
    images = np.stack([ds[i][0][0].numpy() for i in range(n)])
    masks = np.stack([ds[i][1][0].numpy() for i in range(n)])
    return images, masks


def test_items_are_one_channel_float32_images():
    image, mask = ShapesDataset(3, seed=0)[0]
    assert image.shape == mask.shape == (1, SIZE, SIZE)
    assert image.dtype == mask.dtype == torch.float32


def test_masks_are_binary_and_never_empty():
    _, masks = stack(ShapesDataset(50, seed=0), 50)
    assert set(np.unique(masks)) <= {0.0, 1.0}
    assert (masks.sum(axis=(1, 2)) > 0).all()  # every image has at least one blob


def test_same_seed_and_index_give_the_same_image():
    a, b = ShapesDataset(10, seed=7), ShapesDataset(10, seed=7)
    assert torch.equal(a[4][0], b[4][0]) and torch.equal(a[4][1], b[4][1])
    assert not torch.equal(a[4][0], ShapesDataset(10, seed=8)[4][0])  # other seed, other image


def test_fresh_dataset_changes_with_the_epoch_only():
    ds = FreshShapesDataset(10, seed=0)
    ds.set_epoch(1)
    first = ds[4][0]
    assert torch.equal(ds[4][0], first)               # same epoch: same image
    ds.set_epoch(2)
    assert not torch.equal(ds[4][0], first)           # next epoch: a new image
    ds.set_epoch(1)
    assert torch.equal(ds[4][0], first)               # and it is reproducible
    assert not torch.equal(first, ShapesDataset(10, seed=0)[4][0])  # never a fixed-set image


def test_index_out_of_range_raises():
    with pytest.raises(IndexError):
        ShapesDataset(3, seed=0)[3]


def test_mask_lines_up_with_the_bright_pixels():
    # If the mask were shifted or flipped relative to the image, the inside-minus-outside
    # brightness would fall well below CONTRAST, because noise averages to zero.
    images, masks = stack(ShapesDataset(50, seed=0), 50)
    gap = images[masks == 1].mean() - images[masks == 0].mean()
    assert gap == pytest.approx(CONTRAST, abs=0.05)


def test_baselines_leave_room_for_a_learned_model():
    # Check (c): one brightness cutoff must be far from perfect, so the network has to
    # use each pixel's neighbourhood. A fixed blur uses some context and does better,
    # but must still leave clear room for the U-Net to show what learning adds.
    images, masks = stack(ShapesDataset(100, seed=0), 100)
    raw = best_cutoff_dice(images, masks)
    blurred = best_cutoff_dice(images, masks, blur=True)
    assert raw < 0.3
    assert raw < blurred < 0.8


def test_dice_on_known_cases():
    a = np.array([1, 1, 0, 0], dtype=np.float32)
    assert dice(a, a) == 1.0
    assert dice(a, 1 - a) == 0.0
    assert dice(a, np.array([1, 0, 0, 0], dtype=np.float32)) == pytest.approx(2 / 3)  # 2*1 / (2+1)
