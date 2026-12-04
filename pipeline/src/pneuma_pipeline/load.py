"""Load a CT series from a folder of DICOM slices into one 3D volume in Hounsfield units.

Conventions used throughout Pneuma's pipeline:
- Axis order is (z, y, x): slice, row, column.
- z runs from the patient's feet (index 0) towards the head.
- Distances and positions are in millimetres.
- Every volume is standard axial: voxel (k, j, i) sits at origin + (k*dz, j*dy, i*dx) in DICOM patient
  space. Scans stored rotated 180 degrees in-plane are flipped into that layout when they're loaded.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset

AXIAL = [1, 0, 0, 0, 1, 0]   # ImageOrientationPatient of a standard axial slice: rows along +x, columns along +y
# The same slice stored rotated 180 degrees in-plane (rows along -x, columns along -y): 14 of LUNA16's 888 scans
ROTATED = [-1, 0, 0, 0, -1, 0]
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
    # True when the scan was stored rotated 180 degrees in-plane and the loader reversed its rows and columns.
    # Annotations give pixel positions in the stored image, so they need the same flip (annotations.to_volume).
    flipped: bool = False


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


def orientation(s: Dataset) -> str:
    """'axial' or 'rotated' (180 degrees in-plane); anything else is refused, since nothing downstream handles it."""
    cosines = [float(v) for v in s.ImageOrientationPatient]
    for name, expected in (("axial", AXIAL), ("rotated", ROTATED)):
        if np.allclose(cosines, expected, atol=1e-3):
            return name
    raise ValueError(f"slice {s.SOPInstanceUID} is not an axial slice (orientation {cosines})")


def sort_slices(slices: list[Dataset]) -> list[Dataset]:
    """Return the slices ordered along the body axis, feet first.

    Each slice's header records where the slice sits in space, in mm. Sort by the
    coordinate that runs along the body. File names carry no order information.
    """
    first = orientation(slices[0])
    for s in slices:
        if orientation(s) != first:
            raise ValueError(f"slice {s.SOPInstanceUID} is oriented differently from the rest of the series")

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


def seam_grid(z: np.ndarray) -> tuple[float, np.ndarray]:
    """A regular grid for slices whose gaps are uneven only beyond one end of their longest even run.

    LUNA16 keeps one such scan (LIDC-IDRI-0123): 218 slices 1.25 mm apart, then at the feet end a seam of
    0.5 / 0.75 / 0.5 mm gaps and 15 more slices on a grid shifted 0.5 mm. The grid is the long run's, extended
    over the end piece as far as real slices reach. Anything else uneven (gaps in the middle, seams at both
    ends) still raises: I'd rather refuse a scan than guess its geometry. z must be sorted.
    """
    gaps = np.diff(z)
    runs, start = [], 0
    for i in range(1, len(gaps) + 1):
        if i == len(gaps) or abs(gaps[i] - gaps[start]) > GAP_TOLERANCE_MM:
            runs.append((start, i))   # gaps start..i-1, so slices start..i are evenly spaced
            start = i
    a, b = max(runs, key=lambda r: r[1] - r[0])
    if a > 0 and b < len(z) - 1:
        raise ValueError(f"uneven slice gaps on both sides of the longest even run (slices {a}-{b} of {len(z)})")
    dz = float(gaps[a:b].mean())
    below = int(np.floor((z[a] - z[0]) / dz + 1e-6))    # grid points that still lie inside the scan
    above = int(np.floor((z[-1] - z[b]) / dz + 1e-6))
    return dz, z[a] + dz * np.arange(-below, b - a + 1 + above)


def onto_grid(z: np.ndarray, hu: np.ndarray, uids: list[str], grid: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Each grid position's slice: the real slice there (within 0.001 mm) copied exactly, otherwise linear
    interpolation along z between the two real slices around it. Interpolated slices aren't DICOM slices,
    so their SOP UID is "" and no annotation can ever be matched to one."""
    out, out_uids = [], []
    for g in grid:
        i = int(np.argmin(np.abs(z - g)))
        if abs(z[i] - g) < 1e-3:
            out.append(hu[i])
            out_uids.append(uids[i])
            continue
        hi = int(np.searchsorted(z, g))
        w = (g - z[hi - 1]) / (z[hi] - z[hi - 1])
        out.append(((1 - w) * hu[hi - 1] + w * hu[hi]).astype(np.float32))
        out_uids.append("")
    return np.stack(out), out_uids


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
        dz     = slice_spacing(slices)   (a seam at one end: seam_grid + onto_grid instead)
        dy, dx = in-plane pixel spacing from the header
        hu     = stack to_hu(s) for every s in slices      -> shape (z, y, x)
        origin = position of the first sorted slice, reordered to (z, y, x)
        return CTVolume(hu, (dz, dy, dx), origin, series_uid)
    """
    slices = sort_slices(read_slices(folder))
    z = np.array([float(s.ImagePositionPatient[2]) for s in slices])
    try:
        dz, grid = slice_spacing(slices), None
    except ValueError as err:
        if not str(err).startswith("uneven slice gaps"):
            raise
        dz, grid = seam_grid(z)   # raises unless the unevenness is a seam at one end

    # PixelSpacing is [distance between rows, distance between columns] = [y, x].
    dy, dx = (float(v) for v in slices[0].PixelSpacing)

    hu = np.stack([to_hu(s) for s in slices])  # new axis 0 is z
    uids = [str(s.SOPInstanceUID) for s in slices]

    x0, y0, z0 = (float(v) for v in slices[0].ImagePositionPatient)
    if grid is not None:
        hu, uids = onto_grid(z, hu, uids, grid)
        z0 = float(grid[0])

    flipped = orientation(slices[0]) == "rotated"
    if flipped:
        # Stored pixel (row r, col c) sits at x = x0 - c*dx, y = y0 - r*dy. Reversing rows and columns puts the
        # pixel that was at (rows-1, cols-1) first, so the new voxel [0, 0] sits at the old far corner.
        rows, cols = hu.shape[1:]
        hu = np.ascontiguousarray(hu[:, ::-1, ::-1])
        y0, x0 = y0 - (rows - 1) * dy, x0 - (cols - 1) * dx

    return CTVolume(
        hu=hu,
        spacing=(dz, dy, dx),
        origin=(z0, y0, x0),
        series_uid=str(slices[0].SeriesInstanceUID),
        sop_uids=tuple(uids),
        flipped=flipped,
    )
