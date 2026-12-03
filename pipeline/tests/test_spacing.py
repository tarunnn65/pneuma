"""Checks for the LIDC spacing table (step R1).

Acceptance checks, agreed before the code:
  1. IDC matches our loader: for every local scan, IDC's spacing equals what our DICOM loader computed
     (within 0.001 mm) and the shape matches exactly. IDC derives its numbers with its own code;
  2. count matches LUNA16: exactly 888 scans pass the eligibility filter, LUNA16's published number.
     Both rules were measured and only the thickness rule gives 888, so that's the filter.
"""

from pathlib import Path

import numpy as np
import pytest

from pneuma_pipeline.load import load_ct_series
from pneuma_pipeline.nndet import case_ids
from pneuma_pipeline.spacing import eligible, read_spacing

SCANS = Path(__file__).parents[2] / "data" / "lidc_idri"


def local_cts() -> list[Path]:
    if not SCANS.exists():
        return []
    return [ct for patient in sorted(p for p in SCANS.iterdir() if p.is_dir()) for _, ct in case_ids(patient)]


@pytest.mark.skipif(not SCANS.exists(), reason="local data not found")
@pytest.mark.parametrize("ct", local_cts(), ids=lambda p: p.parents[1].name)
def test_idc_matches_our_loader(ct):
    idc = {s.uid: s for s in read_spacing()}[ct.name.removeprefix("CT_")]
    volume = load_ct_series(ct)
    assert idc.regular
    assert np.allclose(idc.spacing, volume.spacing, atol=1e-3), f"IDC {idc.spacing} vs ours {tuple(volume.spacing)}"
    assert idc.shape == volume.hu.shape


def test_eligible_count_matches_luna16():
    series = read_spacing()
    chosen, other = eligible(series, "thickness"), eligible(series, "spacing")
    differ = sorted(f"{s.patient} ({s.thickness} mm thick, {s.spacing[0]:.2f} mm apart)" for s in set(chosen) ^ set(other))
    assert len(chosen) == 888, f"{len(chosen)} eligible; scans the two rules disagree on: {differ}"
