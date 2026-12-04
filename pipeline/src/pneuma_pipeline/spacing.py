"""Voxel spacing across all of LIDC-IDRI, and the target spacing nnDetection will pick (step R1).

The numbers come from IDC's metadata tables, so measuring all ~1,000 scans needs no image downloads.
I fetch them once and commit the result as lidc_spacing.csv (public metadata, one row per CT series),
so the pipeline and tests run offline and always see the same numbers. To refresh it:
    uv run --with idc-index python -m pneuma_pipeline.spacing --fetch
To print the summary:
    uv run python -m pneuma_pipeline.spacing
"""

import csv
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

CSV = resources.files(__package__) / "lidc_spacing.csv"
LUNA16 = resources.files(__package__) / "luna16_subsets.csv"   # LUNA16's official scans and their subsets
MAX_SLICE_MM = 2.5   # LUNA16 drops thicker slices; the nnDetection export uses this filter too
ANISOTROPY = 3       # nnDetection's anisotropy_threshold (planning/experiment/base.py)

# PixelSpacing in DICOM is (row spacing, column spacing): row spacing is the gap between rows, i.e. y.
QUERY = """
SELECT i.SeriesInstanceUID AS series_uid, i.PatientID AS patient_id,
       g.slice_spacing_mm AS z_mm, c.PixelSpacing_row_mm AS y_mm, c.PixelSpacing_col_mm AS x_mm,
       i.instanceCount AS slices, c.Rows AS rows, c.Columns AS cols,
       c.SliceThickness AS thickness_mm, g.regularly_spaced_3d_volume AS regular
FROM index i
JOIN ct_index c ON i.SeriesInstanceUID = c.SeriesInstanceUID
LEFT JOIN volume_geometry_index g ON i.SeriesInstanceUID = g.SeriesInstanceUID
WHERE i.collection_id = 'lidc_idri' AND i.Modality = 'CT'
ORDER BY i.SeriesInstanceUID
"""


@dataclass(frozen=True)
class Series:
    uid: str
    patient: str
    spacing: tuple[float, float, float] | None   # (z, y, x) mm; None when IDC finds the slices irregular
    shape: tuple[int, int, int]                  # (z, y, x) voxels
    thickness: float                             # mm, the DICOM SliceThickness tag
    regular: bool                                # IDC: one orientation, unique positions, even spacing


def fetch(out: Path) -> None:
    """Pull the spacing of every LIDC CT series from IDC and write it as CSV."""
    from idc_index import IDCClient   # only this one-off fetch needs it, so it isn't a pipeline dependency

    client = IDCClient()
    for table in ("ct_index", "volume_geometry_index"):
        client.fetch_index(table)
    client.sql_query(QUERY).to_csv(out, index=False)


def read_spacing(path=CSV) -> list[Series]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return [Series(uid=r["series_uid"], patient=r["patient_id"],
                   spacing=(float(r["z_mm"]), float(r["y_mm"]), float(r["x_mm"])) if r["z_mm"] else None,
                   shape=(int(r["slices"]), int(r["rows"]), int(r["cols"])),
                   thickness=float(r["thickness_mm"]), regular=r["regular"] == "True") for r in rows]


def luna16_subsets() -> dict[str, int]:
    """LUNA16's own scan list: series UID -> the official subset (0-9) it belongs to, 888 scans.

    Read from the zip listings on LUNA16's Zenodo records (3723295 for subsets 0-6, 4121926 for 7-9) on
    2026-12-04; each subset's list matched a SHA-256 computed on Zenodo's page (the hashes are in the tests).
    This, not eligible(), decides which scans Pneuma trains and evaluates on.
    """
    with LUNA16.open() as f:
        return {r["seriesuid"]: int(r["subset"]) for r in csv.DictReader(f)}


def eligible(series: list[Series], by: str = "thickness") -> list[Series]:
    """LUNA16's published filter: regular slices, and slices no thicker than 2.5 mm, by thickness or spacing.

    Kept for reference. By thickness it gives 888 scans, but not LUNA16's 888: it includes LIDC-IDRI-0107,
    which LUNA16 left out for a reason I can't see in the metadata, and excludes 0123, which LUNA16 kept even
    though its slices have a seam (see load.seam_grid). Use luna16_subsets() for the real list.
    """
    def size(s: Series) -> float:
        return s.thickness if by == "thickness" else s.spacing[0]
    return [s for s in series if s.regular and size(s) <= MAX_SLICE_MM + 1e-3]   # 2.5 mm can read as 2.5000001


def target_spacing(spacings: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    """nnDetection's rule (= nnU-Net v2.1): per-axis median, unless one axis is coarse in both mm and voxels.

    Ported from nndet/planning/experiment/v001.py, _target_spacing_base. Inputs are (n, 3) arrays, (z, y, x).
    """
    target = np.median(spacings, axis=0)
    size = np.median(shapes, axis=0)
    worst = int(np.argmax(target))
    others = [a for a in range(3) if a != worst]
    coarse_mm = target[worst] > ANISOTROPY * target[others].min()
    few_voxels = size[worst] * ANISOTROPY < size[others].min()
    if coarse_mm and few_voxels:
        # The median would make voxels too thick, so use a finer percentile, but never finer than the other axes.
        finer = np.percentile(spacings[:, worst], 10)
        if finer < target[others].min():
            finer = target[others].min() + 1e-5
        target[worst] = finer
    return target


def main() -> None:
    if "--fetch" in sys.argv:
        fetch(Path(str(CSV)))
        print(f"wrote {CSV}")
        return
    series = read_spacing()
    print(f"{len(series)} LIDC CT series, {sum(not s.regular for s in series)} with irregular slices")
    by_thickness, by_spacing = eligible(series, "thickness"), eligible(series, "spacing")
    print(f"eligible by thickness: {len(by_thickness)}, by spacing: {len(by_spacing)} (LUNA16 has 888)")
    for s in sorted(set(by_spacing) ^ set(by_thickness), key=lambda s: s.patient):
        print(f"  differs: {s.patient} thickness {s.thickness} mm, spacing {s.spacing[0]:.2f} mm")
    chosen = by_thickness
    z = np.array([s.spacing[0] for s in chosen])
    values, counts = np.unique(z.round(3), return_counts=True)   # 0.625 is stored as 0.62499999 or 0.62500001
    print("slice spacing (mm): " + ", ".join(f"{v:g}: {c}" for v, c in zip(values, counts)))
    target = target_spacing(np.array([s.spacing for s in chosen]), np.array([s.shape for s in chosen]))
    print(f"predicted nnDetection target spacing (z, y, x) mm: {np.round(target, 3)}")


if __name__ == "__main__":
    main()
