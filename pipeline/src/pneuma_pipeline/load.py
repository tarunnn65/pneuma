"""Load a CT series from a folder of DICOM slices into one 3D volume in Hounsfield units.

Conventions used throughout Pneuma's pipeline:
- Axis order is (z, y, x): slice, row, column.
- z runs from the patient's feet (index 0) towards the head.
- Distances and positions are in millimetres.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset

AXIAL = [1, 0, 0, 0, 1, 0]   # ImageOrientationPatient of a standard axial slice: rows along +x, columns along +y
GAP_TOLERANCE_MM = 0.01      # how far slice gaps may differ before we call the series irregular


@dataclass(frozen=True)
class CTVolume:
    """A CT scan as one 3D array, plus the geometry needed to place it in space."""

    hu: np.ndarray                       # shape (n_slices, rows, cols), dtype float32, Hounsfield units
    spacing: tuple[float, float, float]  # (z, y, x) size of one voxel, in mm
    origin: tuple[float, float, float]   # (z, y, x) position of voxel [0, 0, 0] in patient space, in mm
    series_uid: str                      # the DICOM series this volume came from
    # SOP instance UID of each slice, in the same (feet-first) order as hu's z axis. Annotations name
    # their slice by this ID, so looking it up gives the exact slice index without trusting z arithmetic.
    # Empty for volumes built by hand in tests.
    sop_uids: tuple[str, ...] = ()


def read_slices(folder: Path) -> list[Dataset]:
    """Read every .dcm file in `folder` and return the datasets, in no particular order.

    Raise ValueError if the folder has no .dcm files, if any file is not a CT image,
    or if the files do not all belong to the same series.
    """
    paths = sorted(Path(folder).glob("*.dcm"))
    if not paths:
        raise ValueError(f"no .dcm files in {folder}")

    slices = [pydicom.dcmread(p) for p in paths]

    not_ct = [p.name for p, s in zip(paths, slices) if s.get("Modality") != "CT"]
    if not_ct:
        raise ValueError(f"{len(not_ct)} file(s) in {folder} are not CT, e.g. {not_ct[0]}")

    series = {s.SeriesInstanceUID for s in slices}
    if len(series) != 1:
        raise ValueError(f"files in {folder} come from {len(series)} different series")

    return slices


def sort_slices(slices: list[Dataset]) -> list[Dataset]:
    """Return the slices ordered along the body axis, feet first.

    Each slice's header records where the slice sits in space, in mm. Sort by the
    coordinate that runs along the body. File names carry no order information.
    """
    for s in slices:
        if not np.allclose([float(v) for v in s.ImageOrientationPatient], AXIAL, atol=1e-3):
            raise ValueError(f"slice {s.SOPInstanceUID} is not a standard axial slice")

    # ImagePositionPatient is (x, y, z) of the slice's first pixel. In DICOM patient
    # coordinates +z points towards the head, so ascending z means feet first.
    return sorted(slices, key=lambda s: float(s.ImagePositionPatient[2]))


def slice_spacing(slices: list[Dataset]) -> float:
    """Return the distance in mm between neighbouring slices.

    `slices` must already be sorted. Compute the distance from the slices' positions
    rather than trusting the SliceThickness field. Raise ValueError if the gaps are
    not all equal within a small tolerance, for example because a slice is missing.
    """
    if len(slices) < 2:
        raise ValueError("need at least two slices to measure spacing")

    z = np.array([float(s.ImagePositionPatient[2]) for s in slices])
    gaps = np.diff(z)

    if gaps.min() <= 0:
        raise ValueError("two slices share a position, or the slices are not sorted")
    if gaps.max() - gaps.min() > GAP_TOLERANCE_MM:
        raise ValueError(f"uneven slice gaps: {gaps.min():.3f} to {gaps.max():.3f} mm")

    return float(gaps.mean())


def to_hu(ds: Dataset) -> np.ndarray:
    """Convert one slice's stored pixel values to Hounsfield units.

    Return a float32 array of shape (rows, cols).
    """
    stored = ds.pixel_array.astype(np.float32)  # convert first, so the arithmetic cannot overflow
    return stored * float(ds.RescaleSlope) + float(ds.RescaleIntercept)


def load_ct_series(folder: Path) -> CTVolume:
    """Load the CT series stored in `folder` as a CTVolume.

    Pseudocode:
        slices = read_slices(folder)
        slices = sort_slices(slices)
        dz     = slice_spacing(slices)
        dy, dx = in-plane pixel spacing from the header
        hu     = stack to_hu(s) for every s in slices      -> shape (z, y, x)
        origin = position of the first sorted slice, reordered to (z, y, x)
        return CTVolume(hu, (dz, dy, dx), origin, series_uid)
    """
    slices = sort_slices(read_slices(folder))
    dz = slice_spacing(slices)

    # PixelSpacing is [distance between rows, distance between columns] = [y, x].
    dy, dx = (float(v) for v in slices[0].PixelSpacing)

    hu = np.stack([to_hu(s) for s in slices])  # new axis 0 is z

    x0, y0, z0 = (float(v) for v in slices[0].ImagePositionPatient)

    return CTVolume(
        hu=hu,
        spacing=(dz, dy, dx),
        origin=(z0, y0, x0),
        series_uid=str(slices[0].SeriesInstanceUID),
        sop_uids=tuple(str(s.SOPInstanceUID) for s in slices),
    )
