"""Checks for pneuma_sandbox.analysis: blobs, IoU and one-to-one matching."""

import numpy as np
import pytest

from pneuma_sandbox.analysis import components, iou_table, match, match_blobs
from pneuma_sandbox.baselines import box_blur
from pneuma_sandbox.shapes import ShapesDataset


def test_hand_built_case_gives_one_hit_one_miss_one_false_alarm():
    # Check (a). True blob 1: rows 2-5, cols 2-5 (16 px). True blob 2: rows 10-13, cols 10-13.
    # Prediction: the same rows, cols 3-6 (overlap 12, union 20: IoU 0.6), plus a 3x3
    # square that touches nothing. Blob 2 is not predicted at all.
    true_ids = np.zeros((20, 20), dtype=np.int32)
    true_ids[2:6, 2:6] = 1
    true_ids[10:14, 10:14] = 2
    pred = np.zeros((20, 20), dtype=bool)
    pred[2:6, 3:7] = True
    pred[15:18, 2:5] = True
    m = match_blobs(pred, true_ids)
    assert [(t, round(v, 6), area) for t, _, v, area in m.hits] == [(1, 0.6, 16)]
    assert m.misses == [(2, 16)]
    assert [area for _, area in m.false_alarms] == [9]


def test_one_prediction_cannot_find_two_blobs():
    # Check (b). One 4x10 prediction covers two 4x4 true blobs: IoU 16/40 = 0.4 with each,
    # both above 0.1, but it may claim only one of them.
    true_ids = np.zeros((10, 14), dtype=np.int32)
    true_ids[2:6, 2:6] = 1
    true_ids[2:6, 8:12] = 2
    pred = np.zeros((10, 14), dtype=bool)
    pred[2:6, 2:12] = True
    m = match_blobs(pred, true_ids)
    assert (len(m.hits), len(m.misses), len(m.false_alarms)) == (1, 1, 0)
    assert m.hits[0][2] == pytest.approx(0.4)


def test_matching_prefers_more_pairs_over_higher_total_iou():
    # The example from the decision: P1-T1 alone has the highest IoU (0.9), but
    # P1-T2 + P2-T1 finds both blobs, so that pairing wins.
    assert sorted(match(np.array([[0.9, 0.15], [0.2, 0.0]]))) == [(0, 1, 0.15), (1, 0, 0.2)]


def test_with_equal_pair_counts_the_higher_total_iou_wins():
    # Both pairings give 2 pairs; diagonal totals 0.8, the other 0.7.
    assert sorted(match(np.array([[0.6, 0.3], [0.4, 0.2]]))) == [(0, 0, 0.6), (1, 1, 0.2)]


def test_pairs_below_the_threshold_never_match():
    assert match(np.array([[0.09]])) == []
    assert match(np.array([[0.1]])) == [(0, 0, 0.1)]  # the threshold itself counts


def test_corner_touching_pixels_are_separate_blobs():
    # 4-connectivity: diagonal neighbours do not join.
    pred = np.array([[1, 0], [0, 1]], dtype=bool)
    assert components(pred)[1] == 2


def blur_prediction(image):
    """A stand-in predictor until step 4c uses the trained model: blur, then cut off."""
    return box_blur(image) > 0.5


def test_iou_table_matches_a_brute_force_loop():
    # Check (c). Same author, but a different method: one mask comparison per pair.
    ds = ShapesDataset(30, seed=1)
    for i in range(30):
        true_ids = ds.instances(i)
        n_true = true_ids.max()
        assert set(np.unique(true_ids)) == set(range(n_true + 1))  # ids 1..n with no gap
        pred_labels, n_pred = components(blur_prediction(ds[i][0][0].numpy()))
        table = iou_table(pred_labels, n_pred, true_ids, n_true)
        for r in range(n_pred):
            for c in range(n_true):
                a, b = pred_labels == r + 1, true_ids == c + 1
                assert table[r, c] == pytest.approx((a & b).sum() / (a | b).sum())


def test_the_books_balance():
    # Check (d). Every true blob is either found or missed; every predicted blob is
    # either a hit or a false alarm.
    ds = ShapesDataset(200, seed=1)
    for i in range(200):
        true_ids = ds.instances(i)
        pred = blur_prediction(ds[i][0][0].numpy())
        m = match_blobs(pred, true_ids)
        assert len(m.hits) + len(m.misses) == len(np.unique(true_ids[true_ids > 0]))
        assert len(m.hits) + len(m.false_alarms) == components(pred)[1]
