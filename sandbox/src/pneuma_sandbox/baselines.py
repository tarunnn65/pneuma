"""Non-learned baselines for the shapes task. The U-Net has to beat these to mean anything.

- Raw cutoff: one brightness threshold per pixel. Uses no context at all.
- Blur + cutoff: average each pixel with its neighbours first, then threshold.
  A fixed, hand-made use of context: the cheapest version of what a U-Net learns.
"""

import numpy as np

THRESHOLDS = np.linspace(-1, 2, 61)  # cutoffs to try, spanning background (0) to blob (1)


def dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice overlap of two binary arrays: 2|A∩B| / (|A| + |B|). 1 is perfect, 0 is no overlap.

    Pooled: counts pixels over the whole array at once, so with a stack of images every
    pixel weighs the same, and large blobs count for more than small ones.
    """
    return float(2 * (pred * target).sum() / (pred.sum() + target.sum()))


def box_blur(image: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean of each pixel's k x k neighbourhood. Edges are padded by repeating the border."""
    p = k // 2
    padded = np.pad(image, p, mode="edge")
    out = np.zeros_like(image)
    for dy in range(k):
        for dx in range(k):
            out += padded[dy:dy + image.shape[0], dx:dx + image.shape[1]]
    return out / k**2


def best_cutoff_dice(images: np.ndarray, masks: np.ndarray, blur: bool = False) -> float:
    """Best pooled Dice over THRESHOLDS, for a stack of images of shape (n, H, W).

    The threshold is tuned on the same images it is scored on, which flatters the
    baseline slightly. That is fine for a bar the U-Net must clear.
    """
    if blur:
        images = np.stack([box_blur(im) for im in images])
    return max(dice((images > t).astype(np.float32), masks) for t in THRESHOLDS)
