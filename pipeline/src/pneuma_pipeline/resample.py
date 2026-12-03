"""Resample a CT and its label map onto a new voxel grid (step R2).

nnDetection resamples for itself, so this is for the 3D viewer and my own detector. The grid keeps
the centre of voxel [0, 0, 0] where it was (so the origin doesn't change), uses exactly the spacing
asked for, and stops at the last original voxel centre, so nothing is extrapolated beyond the data.

In 1D: 5 slices 2.5 mm apart have centres at 0, 2.5, ..., 10 mm; at 1.25 mm the new centres are
0, 1.25, ..., 10 (9 slices). The half-voxel beyond each outer centre is dropped.

SimpleITK does the work because it resamples in physical mm. Its spacing and origin are (x, y, z)
while ours are (z, y, x), so every value is reversed on its way in.
"""

import numpy as np
import SimpleITK as sitk

from pneuma_pipeline.load import CTVolume

AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)   # array axes = patient axes, as for every scan we load


def grid_shape(shape: tuple[int, ...], spacing: tuple[float, ...], new_spacing: tuple[float, ...]) -> tuple[int, ...]:
    """Voxels per axis on the new grid: as many as fit without the last centre passing the old last centre."""
    # (n_new - 1) * new <= (n_old - 1) * old; the 1e-6 stops 8.0 computed as 7.9999999 from losing a slice
    return tuple(int(np.floor((n - 1) * s / t + 1e-6)) + 1 for n, s, t in zip(shape, spacing, new_spacing))


def _resample(array: np.ndarray, volume: CTVolume, spacing, interpolator, outside: float) -> np.ndarray:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(tuple(float(s) for s in volume.spacing[::-1]))
    image.SetOrigin(tuple(float(o) for o in volume.origin[::-1]))
    image.SetDirection(AXIAL)
    size = grid_shape(array.shape, volume.spacing, spacing)
    out = sitk.Resample(image, [int(n) for n in size[::-1]], sitk.Transform(), interpolator,
                        image.GetOrigin(), tuple(float(s) for s in spacing[::-1]), AXIAL, outside,
                        image.GetPixelID())
    return sitk.GetArrayFromImage(out)


def resample(volume: CTVolume, spacing: tuple[float, float, float]) -> CTVolume:
    """The CT on a grid with the given (z, y, x) spacing in mm, by linear interpolation.

    Linear never leaves the original HU range, unlike a cubic spline, which overshoots at the lung wall.
    Voxels outside the data would come out NaN rather than a plausible HU, so a grid bug can't hide;
    with this grid there are none. The new slices aren't DICOM slices, so sop_uids is left empty.
    """
    hu = _resample(volume.hu.astype(np.float32), volume, spacing, sitk.sitkLinear, float("nan"))
    return CTVolume(hu=hu, spacing=tuple(float(s) for s in spacing), origin=volume.origin,
                    series_uid=volume.series_uid)


def resample_labels(instance_map: np.ndarray, volume: CTVolume, spacing: tuple[float, float, float]) -> np.ndarray:
    """An instance map (0 = background, 1..n = nodules) on the same grid as `resample`, by nearest neighbour.

    IDs are names, not amounts: halfway between nodule 1 and background isn't 0.5, so values are copied, never mixed.
    """
    return _resample(instance_map.astype(np.uint16), volume, spacing, sitk.sitkNearestNeighbor, 0)
