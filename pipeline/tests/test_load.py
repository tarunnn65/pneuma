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


# --- Scans stored rotated 180 degrees in-plane. Check agreed before the code: SimpleITK's own DICOM reader,
# which keeps the stored orientation, gives the same HU at the same mm position as our (flipped) volume.

import SimpleITK as sitk  # noqa: E402

from pneuma_pipeline.nndet import case_ids  # noqa: E402

ALL_CTS = [ct for p in sorted(REPO.glob("data/lidc_idri/LIDC-IDRI-*")) for _, ct in case_ids(p)]


@pytest.mark.parametrize("ct", ALL_CTS, ids=lambda p: p.parents[1].name)
def test_matches_simpleitk_reader(ct):
    ours = load_ct_series(ct)
    if "" in ours.sop_uids:
        pytest.skip("SimpleITK assumes evenly spaced slices; a seam scan is checked by test_seam_scan_0123")
    image = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(ct), ours.series_uid))
    direction = np.array(image.GetDirection()).reshape(3, 3)          # column a: where index axis a points (x, y, z)
    assert np.allclose(np.abs(direction), np.eye(3), atol=1e-6), "not an axis-aligned scan"
    theirs = sitk.GetArrayFromImage(image).astype(np.float32)        # (z, y, x) in SimpleITK's index order
    # Reverse every array axis whose index axis points the negative way, so both arrays run +z, +y, +x.
    reverse = [a for a in range(3) if direction[2 - a, 2 - a] < 0]   # array axis a is index axis 2 - a
    theirs = np.flip(theirs, axis=reverse) if reverse else theirs
    assert np.array_equal(theirs, ours.hu)
    # The voxel that ended up first is at SimpleITK's index n-1 on each reversed axis, 0 on the others.
    size = image.GetSize()                                            # (x, y, z)
    first = [size[a] - 1 if direction[a, a] < 0 else 0 for a in range(3)]
    x, y, z = image.TransformIndexToPhysicalPoint(first)
    assert np.allclose((z, y, x), ours.origin, atol=1e-3), f"SimpleITK puts it at {(z, y, x)}, we say {ours.origin}"
    assert ours.flipped == bool(reverse)


# --- A scan with a seam (step L1). LUNA16 keeps LIDC-IDRI-0123: 218 slices 1.25 mm apart, then at the feet end
# gaps of 0.5 / 0.75 / 0.5 mm and 15 slices on a grid shifted 0.5 mm. Checks agreed before the code: the real
# slices on the main grid equal the DICOM pixels bit for bit (including the one at -286.5 mm, which the
# extended grid lands on), and every interpolated voxel lies between the two real slices it came from.

import pydicom  # noqa: E402

from pneuma_pipeline.load import to_hu  # noqa: E402

SEAM = sorted(REPO.glob("data/lidc_idri/LIDC-IDRI-0123/*/CT_*"))


@pytest.mark.skipif(not SEAM, reason="LIDC-IDRI-0123 is not downloaded into data/")
def test_seam_scan_0123():
    vol = load_ct_series(SEAM[0])
    dicom = {str(d.SOPInstanceUID): d for d in (pydicom.dcmread(p) for p in SEAM[0].glob("*.dcm"))}
    z_real = np.array(sorted(float(d.ImagePositionPatient[2]) for d in dicom.values()))
    by_z = sorted(dicom.values(), key=lambda d: float(d.ImagePositionPatient[2]))
    grid = vol.origin[0] + vol.spacing[0] * np.arange(vol.hu.shape[0])
    assert vol.spacing[0] == pytest.approx(1.25) and vol.hu.shape[0] == 234
    real = [k for k, u in enumerate(vol.sop_uids) if u]
    assert len(real) == 219                                       # the 218-slice run plus the slice at -286.5
    for k in real:                                                # real slices: exact copies at their own z
        d = dicom[vol.sop_uids[k]]
        assert float(d.ImagePositionPatient[2]) == pytest.approx(grid[k], abs=1e-3)
        assert np.array_equal(vol.hu[k], to_hu(d))
    assert vol.sop_uids[int(np.argmin(np.abs(grid + 286.5)))] != ""   # -286.5 mm is a real slice, kept exactly
    for k in (k for k, u in enumerate(vol.sop_uids) if not u):    # interpolated: between the slices around it
        hi = int(np.searchsorted(z_real, grid[k]))
        below, above = to_hu(by_z[hi - 1]), to_hu(by_z[hi])
        assert z_real[hi - 1] < grid[k] < z_real[hi]
        assert np.all(vol.hu[k] >= np.minimum(below, above) - 1e-3) and np.all(vol.hu[k] <= np.maximum(below, above) + 1e-3)
