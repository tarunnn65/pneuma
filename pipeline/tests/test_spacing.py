"""Checks for the LIDC spacing table (step R1).

Acceptance checks, agreed before the code:
  1. IDC matches our loader: for every local scan, IDC's spacing equals what our DICOM loader computed
     (within 0.001 mm) and the shape matches exactly. IDC derives its numbers with its own code;
  2. count matches LUNA16: exactly 888 scans pass the eligibility filter, LUNA16's published number.
     Both rules were measured and only the thickness rule gives 888, so that's the filter.
     Superseded in step L1: once LUNA16's own list was in hand, the thickness rule's 888 turned out to swap
     one scan (0107 in, 0123 out). The count matched by coincidence, so the check is now on the set:
  3. the scan list equals Zenodo's: each subset's list hashes to the SHA-256 computed on LUNA16's Zenodo
     page, all 888 scans exist in LIDC-IDRI, and the thickness rule differs from it by exactly 0107 and 0123.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from pneuma_pipeline.load import load_ct_series
from pneuma_pipeline.nndet import case_ids
from pneuma_pipeline.spacing import eligible, luna16_subsets, read_spacing

SCANS = Path(__file__).parents[2] / "data" / "lidc_idri"


def local_cts() -> list[Path]:
    if not SCANS.exists():
        return []
    return [ct for patient in sorted(p for p in SCANS.iterdir() if p.is_dir()) for _, ct in case_ids(patient)]


@pytest.mark.skipif(not SCANS.exists(), reason="local data not found")
@pytest.mark.parametrize("ct", local_cts(), ids=lambda p: p.parents[1].name)
def test_idc_matches_our_loader(ct):
    idc = {s.uid: s for s in read_spacing()}[ct.name.removeprefix("CT_")]
    if not idc.regular:
        pytest.skip("IDC gives no single slice spacing for an irregular scan (0123's seam: test_load checks it)")
    volume = load_ct_series(ct)
    assert np.allclose(idc.spacing, volume.spacing, atol=1e-3), f"IDC {idc.spacing} vs ours {tuple(volume.spacing)}"
    assert idc.shape == volume.hu.shape


# SHA-256 of each subset's sorted series UIDs (one per line, newline-terminated), computed in the browser on
# Zenodo's zip previews (records 3723295 and 4121926) on 2026-12-04.
ZENODO_SHA256 = {
    0: "99bc22974d0f789c7e128b52239f2e17ac84d25c4b95247f040b87a9c87f2552",
    1: "747a279e1f21ed7d5d3fcb5388f5609b0423b0190db07055cb4682167cf273ad",
    2: "ba8a2c74b6f47a51d9d58d72330983f56501d0b11ee41208782498315567b1be",
    3: "3abb688e799cfdf52322d723058ae2b9090626f34573775acccfe7d89f267fe0",
    4: "dcef49f3c67cddb4ad86e147b0541b8c70c0348efc753c0f2f053aa271755d7e",
    5: "1967c64986ceed9e9c32c712ad6aeafbada4aa7b6210514b92e9c9d9787cf6a3",
    6: "a409971fcbb948242816e0994f3a60f7b7ab35959a358ee9fc202c61a8ea3531",
    7: "2d94205227c681f634a615ba26c12ca1a415d5be04e279163768bd0d625ad465",
    8: "12a45287954907b42d8cc59aeac7e0cae7a3716728f0b8a1d5d91e0b7bedf37f",
    9: "1fd1cb9c411e54d237e88fe7ccbce1b623859dec679310bea9c3b6e81360c6a7",
}


def test_luna16_list_matches_zenodo():
    subsets = luna16_subsets()
    for k, expected in ZENODO_SHA256.items():
        uids = sorted(u for u, s in subsets.items() if s == k)
        assert hashlib.sha256(("\n".join(uids) + "\n").encode()).hexdigest() == expected, f"subset {k} differs"
    assert len(subsets) == 888
    assert set(subsets) <= {s.uid for s in read_spacing()}, "a LUNA16 scan isn't in LIDC-IDRI"


def test_thickness_rule_swaps_one_scan():
    table = {s.uid: s.patient for s in read_spacing()}
    rule = {s.uid for s in eligible(read_spacing())}
    official = set(luna16_subsets())
    assert sorted(table[u] for u in rule - official) == ["LIDC-IDRI-0107"]   # left out by LUNA16, reason unknown
    assert sorted(table[u] for u in official - rule) == ["LIDC-IDRI-0123"]   # kept by LUNA16 despite its seam
