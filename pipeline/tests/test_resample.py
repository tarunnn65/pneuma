"""Checks for the resampler (step R2). They need the local scans and XML in data/.

Acceptance checks, agreed before the code, at 1 mm cubes (the likely viewer grid) and at nnDetection's
predicted target, on the 7 LUNA16-eligible scans:
  1. matches SciPy: map_coordinates, a separate library, evaluated at the same mm positions gives the same
     CT (linear) and labels (nearest: identical except voxels exactly on a tie, which may break either way;
     first agreed as 99.9% agreement, which failed on 0033's 454-voxel nodule with 2 tie voxels);
  2. nodule centres stay put: within half the original voxel size on each axis, in mm;
  3. nodule volumes kept: first agreed as within 10%, but ~5 mm nodules are mostly boundary voxels and changed
     by up to 17% whichever label method is used. So each nodule gets a worst-case half-voxel shell bound
     (see shell_bound), and the total volume of all nodules must change by at most 3%: boundary flips
     cancel out across nodules, but a grid bug biases them all the same way (a 2% stretch gives +6%);
  4. properties: the same spacing gives back the same volume (labels exactly, CT within 1e-6 HU, since
     floating-point index maths leaves ~2e-11 HU of noise); no nodule ID is lost or invented;
     resampled HU stays inside the original min/max (and is never NaN, i.e. never outside the data).
"""

from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from pneuma_pipeline.annotations import consensus_labels, find_ct_xml, group_marks, read_lidc_xml, to_volume
from pneuma_pipeline.load import CTVolume, load_ct_series
from pneuma_pipeline.nndet import case_ids
from pneuma_pipeline.resample import resample, resample_labels
from pneuma_pipeline.spacing import eligible, read_spacing

DATA = Path(__file__).parents[2] / "data"
pytestmark = pytest.mark.skipif(not (DATA / "lidc_idri").exists(), reason="local data not found")
TARGETS = {"1mm": (1.0, 1.0, 1.0), "nndet": (1.25, 0.703125, 0.703125)}


def eligible_cts() -> dict[str, Path]:
    if not (DATA / "lidc_idri").exists():
        return {}
    luna16 = {s.uid for s in eligible(read_spacing())}
    cts = {case: ct for p in sorted((DATA / "lidc_idri").iterdir()) if p.is_dir() for case, ct in case_ids(p)}
    return {case: ct for case, ct in cts.items() if ct.name.removeprefix("CT_") in luna16}


CASES = eligible_cts()


@cache
def scan(case: str) -> tuple[CTVolume, np.ndarray]:
    volume = load_ct_series(CASES[case])
    marks = to_volume(read_lidc_xml(find_ct_xml(volume.series_uid, DATA / "lidc_xml")), volume)
    return volume, consensus_labels(group_marks(marks, volume), volume).instance_map(volume.hu.shape)


@cache
def resampled(case: str, target: str) -> tuple[CTVolume, np.ndarray]:
    volume, labels = scan(case)
    return resample(volume, TARGETS[target]), resample_labels(labels, volume, TARGETS[target])


def scipy_resample(array: np.ndarray, old: CTVolume, new: CTVolume, order: int) -> np.ndarray:
    """SciPy's answer on the same grid: new voxel centre in mm -> old continuous index, one slice at a time."""
    out = np.empty(new.hu.shape, dtype=np.float64)
    _, ny, nx = new.hu.shape
    yy, xx = np.meshgrid(np.arange(ny) * new.spacing[1] / old.spacing[1],
                         np.arange(nx) * new.spacing[2] / old.spacing[2], indexing="ij")
    for k in range(new.hu.shape[0]):   # one slice at a time: the full coordinate grid would take ~1 GB
        zz = np.full_like(yy, k * new.spacing[0] / old.spacing[0])   # same origin, so index = mm offset / spacing
        out[k] = ndimage.map_coordinates(array, [zz, yy, xx], order=order, mode="nearest")
    return out


def centres_and_volumes(labels: np.ndarray, volume: CTVolume) -> dict[int, tuple[np.ndarray, float]]:
    ids = [int(k) for k in np.unique(labels) if k]
    centres = ndimage.center_of_mass(labels > 0, labels, ids)
    counts = ndimage.sum_labels(labels > 0, labels, ids)
    return {k: (np.array(volume.origin) + np.array(c) * volume.spacing, n * np.prod(volume.spacing))
            for k, c, n in zip(ids, centres, counts)}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_matches_scipy(case, target):
    (volume, labels), (new, new_labels) = scan(case), resampled(case, target)
    assert np.allclose(new.hu, scipy_resample(volume.hu.astype(np.float64), volume, new, order=1), atol=0.01)
    theirs = scipy_resample(labels.astype(np.float64), volume, new, order=0).astype(np.uint16)
    # A new voxel exactly halfway between two old ones (old index x.5 on some axis) is a tie, and the libraries
    # may break it differently. Everywhere else the two must agree exactly.
    halfway = [np.abs(np.arange(n) * t / s % 1 - 0.5) < 1e-6 for n, t, s in zip(new.hu.shape, new.spacing, volume.spacing)]
    tie = halfway[0][:, None, None] | halfway[1][None, :, None] | halfway[2][None, None, :]
    differ = new_labels != theirs
    assert not (differ & ~tie).any(), f"{(differ & ~tie).sum()} label voxels differ off a tie"
    print(f"{case} {target}: {differ.sum()} label voxels differ, all on ties")


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_nodule_centres_and_volumes(case, target):
    (volume, labels), (new, new_labels) = scan(case), resampled(case, target)
    before, after = centres_and_volumes(labels, volume), centres_and_volumes(new_labels, new)
    assert after.keys() == before.keys(), "a nodule ID was lost or invented"
    for k, (centre, size) in before.items():
        moved = np.abs(after[k][0] - centre)
        assert np.all(moved <= np.array(volume.spacing) / 2), f"nodule {k} moved {moved.round(2)} mm"
        assert abs(after[k][1] - size) <= shell_bound(size, volume, new), f"nodule {k}: {size:.0f} -> {after[k][1]:.0f} mm^3"


@pytest.mark.parametrize("target", TARGETS)
def test_total_nodule_volume(target):
    def total(labels: np.ndarray, volume: CTVolume) -> float:
        return sum(size for _, size in centres_and_volumes(labels, volume).values())
    before = sum(total(*scan(case)[::-1]) for case in CASES)
    after = sum(total(*resampled(case, target)[::-1]) for case in CASES)
    assert abs(after - before) <= 0.03 * before, f"all nodules: {before:.0f} -> {after:.0f} mm^3"


def shell_bound(size: float, old: CTVolume, new: CTVolume) -> float:
    """How much volume a shell half a voxel thick could add or remove, on a sphere of the same volume.

    Resampling only moves the boundary, by up to half a voxel, so small nodules (mostly boundary) are allowed
    a bigger fraction than large ones. The larger of the two grids' coarsest axes is used as the voxel size.
    """
    radius = (3 * size / (4 * np.pi)) ** (1 / 3)
    return 4 * np.pi * radius**2 * max(max(old.spacing), max(new.spacing)) / 2


@pytest.mark.parametrize("case", CASES)
def test_same_spacing_is_identity(case):
    volume, labels = scan(case)
    same = resample(volume, volume.spacing)
    assert same.origin == volume.origin and same.spacing == tuple(volume.spacing)
    # SimpleITK maps mm back to indices in floating point, landing ~1e-11 voxel off centre, so linear blends in a
    # trace (~2e-11 HU) of the neighbour; labels (nearest) come back exactly
    assert np.allclose(same.hu, volume.hu, rtol=0, atol=1e-6)
    assert np.array_equal(resample_labels(labels, volume, volume.spacing), labels)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_hu_stays_in_range(case, target):
    volume, new = scan(case)[0], resampled(case, target)[0]
    assert not np.isnan(new.hu).any(), "a voxel fell outside the data"
    assert volume.hu.min() <= new.hu.min() and new.hu.max() <= volume.hu.max()
