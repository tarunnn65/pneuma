"""Object-level evaluation: which true blobs did a predicted mask find?

Pixel Dice says how much of the blob area was covered. This module asks the detection
question instead: of the blobs that exist, how many were found, and how many predicted
blobs match nothing? It is the single-threshold version of what LUNA16's FROC measures.

1. Cut the predicted mask into blobs (connected components, 4-connected).
2. Measure the IoU of every (predicted blob, true blob) pair.
3. Pair them one-to-one, keeping only pairs with IoU >= threshold, choosing the pairing
   with the most matches (and, among equals, the highest total IoU).
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize

IOU_THRESHOLD = 0.1
FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)  # cross: up, down, left, right only


def components(pred_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label map (int32; 0 = background, blobs 1..n) and n, for a yes/no mask."""
    labels, n = ndimage.label(pred_mask > 0, structure=FOUR_CONNECTED)
    return labels.astype(np.int32), n


def iou_table(pred_labels: np.ndarray, n_pred: int, true_labels: np.ndarray, n_true: int) -> np.ndarray:
    """IoU of predicted blob r+1 with true blob c+1, as an (n_pred, n_true) float array.

    Both label maps must number their blobs 1..n with no gaps. Every pixel falls in exactly
    one (pred label, true label) cell, so one count over all pixels gives every overlap.
    """
    cell = pred_labels.astype(np.int64) * (n_true + 1) + true_labels
    counts = np.bincount(cell.ravel(), minlength=(n_pred + 1) * (n_true + 1)).reshape(n_pred + 1, n_true + 1)
    overlap = counts[1:, 1:]
    pred_area = counts[1:, :].sum(axis=1)  # every pixel of the predicted blob, matched or not
    true_area = counts[:, 1:].sum(axis=0)
    return overlap / (pred_area[:, None] + true_area[None, :] - overlap)


def match(iou: np.ndarray, threshold: float = IOU_THRESHOLD) -> list[tuple[int, int, float]]:
    """One-to-one pairs (row, col, iou) with iou >= threshold: the most pairs possible,
    and among pairings with that many, the highest total IoU.

    The Hungarian algorithm maximises a total score. Each valid pair scores big + IoU, with
    big larger than the most pairs possible, so one extra pair always outweighs any IoU gain.
    Invalid pairs score 0; the algorithm may still return them, and they are dropped.
    """
    valid = iou >= threshold
    if not valid.any():
        return []
    big = min(iou.shape) + 1
    rows, cols = optimize.linear_sum_assignment(np.where(valid, big + iou, 0.0), maximize=True)
    return [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols) if valid[r, c]]


@dataclass
class Matches:
    hits: list[tuple[int, int, float, int]]  # (true id, pred label, iou, true area in px)
    misses: list[tuple[int, int]]            # (true id, true area in px)
    false_alarms: list[tuple[int, int]]      # (pred label, pred area in px)


def match_blobs(pred_mask: np.ndarray, true_ids: np.ndarray, threshold: float = IOU_THRESHOLD) -> Matches:
    """Match the blobs of a yes/no prediction to a true instance map (0 = background).

    Only ids that appear in `true_ids` count as true blobs (an ellipse can lose all its pixels).
    """
    pred_labels, n_pred = components(pred_mask)
    present = np.unique(true_ids[true_ids > 0])
    true_labels = np.where(true_ids > 0, np.searchsorted(present, true_ids) + 1, 0)  # renumber 1..n
    n_true = len(present)
    pred_area = np.bincount(pred_labels.ravel(), minlength=n_pred + 1)[1:]
    true_area = np.bincount(true_labels.ravel(), minlength=n_true + 1)[1:]

    pairs = match(iou_table(pred_labels, n_pred, true_labels, n_true), threshold)
    found_true, found_pred = {c for _, c, _ in pairs}, {r for r, _, _ in pairs}
    return Matches(
        hits=[(int(present[c]), r + 1, v, int(true_area[c])) for r, c, v in pairs],
        misses=[(int(present[c]), int(true_area[c])) for c in range(n_true) if c not in found_true],
        false_alarms=[(r + 1, int(pred_area[r])) for r in range(n_pred) if r not in found_pred],
    )
