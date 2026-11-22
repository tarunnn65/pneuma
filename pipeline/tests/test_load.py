"""Checks for pneuma_pipeline.load against the downloaded LIDC-IDRI-0001 scan.

Skipped when the scan is not on disk. Run from the repo root with: uv run pytest
"""

import random
from pathlib import Path

import numpy as np
import pytest

from pneuma_pipeline.load import load_ct_series, read_slices, slice_spacing, sort_slices

REPO = Path(__file__).resolve().parents[2]
CT_DIRS = sorted(REPO.glob("data/lidc_idri/LIDC-IDRI-0001/*/CT_*"))
pytestmark = pytest.mark.skipif(not CT_DIRS, reason="LIDC-IDRI-0001 is not downloaded into data/")


@pytest.fixture(scope="module")
def ct_dir() -> Path:
    return CT_DIRS[0]


@pytest.fixture(scope="module")
def vol(ct_dir):
    return load_ct_series(ct_dir)


def test_read_slices_finds_every_file(ct_dir):
    assert len(read_slices(ct_dir)) == 133


def test_sort_does_not_depend_on_input_order(ct_dir):
    slices = read_slices(ct_dir)
    shuffled = slices[:]
    random.Random(0).shuffle(shuffled)
    uids = lambda ss: [s.SOPInstanceUID for s in ss]  # SOPInstanceUID: a unique id per slice
    assert uids(sort_slices(shuffled)) == uids(sort_slices(slices))


def test_spacing_rejects_a_missing_slice(ct_dir):
    slices = sort_slices(read_slices(ct_dir))
    del slices[60]                                     # leaves one gap twice as wide as the rest
    with pytest.raises(ValueError):
        slice_spacing(slices)


def test_shape_and_dtype(vol):
    assert vol.hu.shape == (133, 512, 512)
    assert vol.hu.dtype == np.float32


def test_spacing(vol):
    dz, dy, dx = vol.spacing
    assert (dy, dx) == pytest.approx((0.703125, 0.703125))
    assert 0.5 < dz < 5.0                              # a plausible gap between CT slices, in mm


def test_hu_values_look_like_a_chest(vol):
    hu = vol.hu
    assert hu.min() >= -3100 and hu.max() <= 4000      # nothing outside what CT can store
    assert (hu < -900).mean() > 0.3                    # lots of air: lungs plus outside the body
    assert (hu > 200).mean() > 0.01                    # some bone: spine and ribs
