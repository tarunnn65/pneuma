"""Checks for pneuma_pipeline.window. Uses small made-up arrays, so no scan is needed."""

import numpy as np
import pytest

from pneuma_pipeline.window import LUNG, SOFT_TISSUE, Window, apply_window

W = Window(center=0, width=200)  # low edge -100 HU, high edge +100 HU


def test_edges_and_middle():
    out = apply_window(np.array([-100.0, 0.0, 100.0]), W)
    assert out == pytest.approx([0.0, 0.5, 1.0])


def test_values_outside_the_window_are_clipped():
    out = apply_window(np.array([-3000.0, -101.0, 101.0, 3000.0]), W)
    assert out == pytest.approx([0.0, 0.0, 1.0, 1.0])


def test_shape_kept_and_output_is_float32():
    hu = np.zeros((3, 4, 5), dtype=np.int16)  # integer input must still come out as float32
    out = apply_window(hu, W)
    assert out.shape == (3, 4, 5)
    assert out.dtype == np.float32


def test_width_must_be_positive():
    with pytest.raises(ValueError):
        apply_window(np.zeros(3), Window(center=0, width=0))


def test_lung_window_separates_air_lung_and_tissue():
    air, lung, tissue, bone = apply_window(np.array([-1000.0, -850.0, 40.0, 700.0]), LUNG)
    assert air < lung < tissue          # each step up in density is brighter
    assert lung - air > 0.05            # air and lung are clearly different greys
    assert bone == 1.0                  # bone is above the window: pure white


def test_soft_tissue_window_resolves_what_the_lung_window_flattens():
    blood, muscle = np.array([40.0]), np.array([50.0])
    lung_gap = apply_window(muscle, LUNG) - apply_window(blood, LUNG)
    soft_gap = apply_window(muscle, SOFT_TISSUE) - apply_window(blood, SOFT_TISSUE)
    assert soft_gap[0] > 3 * lung_gap[0]                          # same 10 HU, much bigger brightness step
    assert apply_window(np.array([-850.0]), SOFT_TISSUE)[0] == 0  # lung is pure black here
