"""Synthetic segmentation data for the 2D U-Net warm-up: noisy images with bright ellipses.

Each image is background plus 1 to 3 ellipses that are slightly brighter, with Gaussian
noise over everything. The noise is strong enough that one pixel's brightness is not
enough to tell blob from background: the network has to look at the neighbourhood.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

SIZE = 128                 # images are SIZE x SIZE pixels
MAX_BLOBS = 3              # each image has 1 to MAX_BLOBS ellipses
RADIUS_RANGE = (3.0, 20.0) # ellipse semi-axes, in pixels
CONTRAST = 1.0             # how much brighter a blob is than the background
NOISE_STD = 1.6            # standard deviation of the Gaussian noise; high enough that a fixed blur struggles


def make_sample(rng: np.random.Generator, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Return one (image, mask) pair, both float32 of shape (size, size).

    `mask` is exactly 0 or 1 (1 inside an ellipse). Ellipses may overlap.
    """
    yy, xx = np.mgrid[0:size, 0:size]  # row and column index of every pixel
    mask = np.zeros((size, size), dtype=bool)
    r_max = RADIUS_RANGE[1]

    for _ in range(rng.integers(1, MAX_BLOBS + 1)):
        cy, cx = rng.uniform(r_max, size - r_max, size=2)  # keep the centre away from the border
        ry, rx = rng.uniform(*RADIUS_RANGE, size=2)
        angle = rng.uniform(0, np.pi)
        # Rotate each pixel's offset from the centre into the ellipse's own axes.
        dy, dx = yy - cy, xx - cx
        u = dx * np.cos(angle) + dy * np.sin(angle)
        v = -dx * np.sin(angle) + dy * np.cos(angle)
        mask |= (u / rx) ** 2 + (v / ry) ** 2 <= 1

    image = CONTRAST * mask + rng.normal(0.0, NOISE_STD, size=(size, size))
    return image.astype(np.float32), mask.astype(np.float32)


class ShapesDataset(Dataset):
    """`n` synthetic samples. Item `i` is always the same image for a given `seed`.

    Use different seeds for training and validation so they never share images.
    Each item is (image, mask), both tensors of shape (1, SIZE, SIZE): one channel.
    """

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= i < self.n:
            raise IndexError(i)
        image, mask = make_sample(self._rng(i))
        return torch.from_numpy(image)[None], torch.from_numpy(mask)[None]  # add channel axis

    def _rng(self, i: int) -> np.random.Generator:
        # A generator seeded from (seed, i): reproducible per item, with no shared state,
        # so items can be loaded in any order or in parallel and still match.
        return np.random.default_rng([self.seed, i])


class FreshShapesDataset(ShapesDataset):
    """Like ShapesDataset, but `set_epoch(e)` switches to a completely new set of images.

    The training loop calls set_epoch at the start of every epoch, so no training image is
    ever seen twice and the model cannot memorise its data. Still reproducible: the same
    (seed, epoch, i) always gives the same image.
    """

    def __init__(self, n: int, seed: int):
        super().__init__(n, seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _rng(self, i: int) -> np.random.Generator:
        # The extra entry makes these streams distinct from every ShapesDataset stream.
        return np.random.default_rng([self.seed, self.epoch, i, 0])
