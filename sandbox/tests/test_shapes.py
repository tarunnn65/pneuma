"""Checks for pneuma_sandbox.shapes, the synthetic data for the 2D U-Net warm-up."""

import hashlib

import numpy as np
import pytest
import torch

from pneuma_sandbox.baselines import best_cutoff_dice, dice
from pneuma_sandbox.shapes import CONTRAST, SIZE, FreshShapesDataset, ShapesDataset, paint_ellipses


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


# --- Instance ids (step 4a) ---

def fingerprint(ds, n):
    h = hashlib.sha256()
    for i in range(n):
        image, mask = ds[i]
        h.update(image.numpy().tobytes())
        h.update(mask.numpy().tobytes())
    return h.hexdigest()


def test_adding_instance_ids_changed_no_image_or_mask():
    # Check (a). These hashes were taken from the code *before* instance ids were added,
    # so they are not written by the same hand as the new code. If the random numbers were
    # drawn in a different order, every image would change and these would not match.
    # (Hashes are exact floats, so a different NumPy version or platform could break them.)
    assert fingerprint(ShapesDataset(200, seed=1), 200) == (
        "0d0750081c8e7afae9143b7c7e1bb89cbb47097b2c8d0a902f34ab9dbccec689")
    fresh = FreshShapesDataset(20, seed=0)
    fresh.set_epoch(3)
    assert fingerprint(fresh, 20) == "1c704e0748a8523b19f6b89e7188393f535eb13b786c2aa01e8174533536f870"


def test_pixels_with_an_id_are_exactly_the_mask():
    # Check (b).
    ds = ShapesDataset(200, seed=1)
    for i in range(200):
        instances = ds.instances(i)
        assert instances.dtype == np.int32 and instances.shape == (SIZE, SIZE)
        assert np.array_equal(instances > 0, ds[i][1][0].numpy() == 1)
        assert instances.max() <= 3


def test_two_equal_circles_split_along_the_halfway_line():
    # Check (c), from geometry: for two equal circles every rule of "nearest centre" splits
    # the overlap on the line halfway between the centres. Centres at x = 54 and x = 70,
    # so that line is x = 62; pixels on it are exact ties and go to the lower id, 1.
    instances = paint_ellipses([(64, 54, 10, 10, 0.0), (64, 70, 10, 10, 0.0)])
    xx = np.mgrid[0:SIZE, 0:SIZE][1]
    expected = np.where(instances > 0, np.where(xx <= 62, 1, 2), 0)
    assert np.array_equal(instances, expected)
    assert instances[64, 60] == instances[64, 62] == 1 and instances[64, 63] == 2  # inside the overlap


def test_ownership_uses_size_relative_distance_not_pixel_distance():
    # Big circle (radius 20) centred at x = 54, small one (radius 4) at x = 70, on row 64.
    # Pixel x = 67 is 3 px from the small centre and 13 px from the big one, so pixel distance
    # would give it to the small circle. In radii it is 13/20 = 0.65 into the big one and
    # 3/4 = 0.75 into the small one, so it belongs to the big one. Pixel x = 69 is 1/4 into
    # the small one and 15/20 into the big one, so it stays with the small one.
    instances = paint_ellipses([(64, 54, 20, 20, 0.0), (64, 70, 4, 4, 0.0)])
    assert instances[64, 67] == 1
    assert instances[64, 69] == 2


def test_a_small_ellipse_at_a_big_ones_centre_can_vanish():
    # The known cost of size-relative ownership: every pixel of the small circle is deeper
    # (in radii) inside the big one, so the small circle's id never appears.
    instances = paint_ellipses([(64, 64, 20, 20, 0.0), (64, 64, 3, 3, 0.0)])
    assert set(np.unique(instances)) == {0, 1}


def test_instances_out_of_range_raises():
    with pytest.raises(IndexError):
        ShapesDataset(3, seed=0).instances(3)
