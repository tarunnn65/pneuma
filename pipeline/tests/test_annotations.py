"""Checks for the LIDC XML parser (step C1). They need the local scans and XML in data/, and skip without them.

Acceptance checks, agreed before the parser was written:
  1. counts match a raw count of the XML tags (regular expressions, not ElementTree). It's a second code
     path, but by the same author as the parser, so a shared misunderstanding would pass: the weakest check;
  2. every mark sits on a real slice of its CT: the SOP UID exists and the z in mm matches the DICOM header;
  3. every outline agrees with IDC's SEG mask for that reader and nodule (made by pylidc, not by us),
     revised after the first version failed: see `disagreement`;
  4. a picture judged by eye (made by a separate script, not a test).
"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pydicom
import pytest
from scipy import ndimage

from pneuma_pipeline.annotations import RATINGS, find_ct_xml, read_lidc_xml

ROOT = Path(__file__).parents[2] / "data"
SCANS = sorted((ROOT / "lidc_idri").glob("LIDC-IDRI-*")) if (ROOT / "lidc_idri").exists() else []
pytestmark = pytest.mark.skipif(not SCANS or not (ROOT / "lidc_xml").exists(), reason="local LIDC data not found")


def ct_folder(scan: Path) -> Path:
    return next(scan.glob("*/CT_*"))


def xml_for(scan: Path) -> Path:
    return find_ct_xml(ct_folder(scan).name.removeprefix("CT_"), ROOT / "lidc_xml")


def raw_counts(text: str) -> Counter:
    """Count marks per (reader, kind) straight from the text, without an XML parser."""
    counts = Counter()
    for reader, session in enumerate(re.split(r"<readingSession>", text)[1:]):
        for block in re.findall(r"<unblindedReadNodule>(.*?)</unblindedReadNodule>", session, re.S):
            single = block.count("<roi>") == 1 and block.count("<edgeMap>") == 1
            counts[reader, "small" if single else "nodule"] += 1
        counts[reader, "non_nodule"] += len(re.findall(r"<nonNodule>", session))
    return counts


def test_finds_the_ct_reading_not_the_xray_reading():
    scan = ROOT / "lidc_idri" / "LIDC-IDRI-0001"
    assert xml_for(scan).name == "069.xml"  # 068.xml is a chest X-ray reading of the same patient


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_counts_match_the_raw_xml(scan):
    path = xml_for(scan)
    marks = read_lidc_xml(path)
    assert Counter((m.reader, m.kind) for m in marks) == +raw_counts(path.read_text())
    points = sum(len(r.points) for m in marks for r in m.rois)
    assert points == len(re.findall(r"<edgeMap>|<locus>", path.read_text()))
    assert all(set(m.ratings) <= set(RATINGS) for m in marks)  # malignancy is never stored


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_every_mark_sits_on_a_real_slice(scan):
    headers = [pydicom.dcmread(p, stop_before_pixels=True) for p in ct_folder(scan).glob("*.dcm")]
    z_of = {h.SOPInstanceUID: float(h.ImagePositionPatient[2]) for h in headers}
    rows, cols = headers[0].Rows, headers[0].Columns
    for m in read_lidc_xml(xml_for(scan)):
        for r in m.rois:
            assert r.sop_uid in z_of, f"{m.label}: slice {r.sop_uid} is not in the CT"
            assert r.z_mm == pytest.approx(z_of[r.sop_uid], abs=0.01)
            assert ((r.points >= 0) & (r.points < [rows, cols])).all()


def seg_masks(scan: Path) -> dict[str, list]:
    """IDC's SEG files by the reader's label: label -> list of (z_mm per frame, frames as bool array)."""
    out = {}
    for folder in scan.glob("*/SEG_*"):
        ds = pydicom.dcmread(next(folder.glob("*.dcm")))
        label = ds.SegmentSequence[0].SegmentLabel.split(" - Annotation ", 1)[1]
        z = [float(f.PlanePositionSequence[0].ImagePositionPatient[2]) for f in ds.PerFrameFunctionalGroupsSequence]
        out.setdefault(label, []).append((z, ds.pixel_array.reshape(len(z), ds.Rows, ds.Columns).astype(bool)))
    return out


TOUCHING, SWAPPED_AT_MOST = 0.90, 0.10  # wide margins, so the check doesn't hinge on these 10 scans


def disagreement(m, z_seg: list[float], frames: np.ndarray) -> str | None:
    """Why one reader's outlines disagree with one SEG, or None if they agree.

    Check 3 tests pylidc's drawing convention rather than a tolerance. pylidc fills only the pixels
    *inside* the traced line, like counting the field inside a fence but not the posts. So for a
    correct parse:
      (a) no edge point lies inside the mask, on any slice;
      (b) the outline touches the mask (diagonals count) far better than the same outline with
          x and y swapped: at least 90% of its edge points versus at most 10% for the swap. The
          swap is a built-in control for the mistake this parser is most likely to make. It is
          skipped for an outline whose swapped copy overlaps its own position (its row range and
          column range overlap, so it sits on the image diagonal). Swapping mirrors across that
          diagonal, so a roundish nodule there lands back on itself and the control can't tell a
          right parse from a wrong one. 0188's nodule "12" at (row 354, col 358) is one: 42% swapped;
      (c) every SEG slice is one of the outline's slices, and an outline slice the SEG lacks
          encloses no interior pixels (a tiny outline that is all edge, so pylidc stored nothing).

    Why not a tolerance: I tried three. Exactly on the mask failed everywhere, because of the
    convention above. "95% touching" failed on 2 small outlines (12-20 edge points per slice, so
    one stray point costs 5-8%). "At most 2 stray points per slice" failed on 0001's spiculated
    nodule, where every traced spike leaves a spur with nothing inside it (up to 10 points, 4 px
    out). Each new number would have been fitted to whichever shape failed last. The convention
    and the swap control separate a right parse (99.3% touching, 0% inside) from a wrong one
    (0.06% when swapped) without tuning. I set the 90% / 10% margins after seeing 92% as the
    worst outline, so they are wide on purpose rather than tight.
    """
    rois = [r for r in m.rois if r.inclusion]
    if any(all(abs(z - r.z_mm) >= 0.01 for r in rois) for z in z_seg):
        return "the SEG has a slice the outline lacks"
    touching, swapped, total = 0, 0, 0
    for r in rois:
        k = [i for i, z in enumerate(z_seg) if abs(z - r.z_mm) < 0.01]
        if not k:
            edge = np.zeros(frames.shape[1:], bool)
            edge[r.points[:, 0], r.points[:, 1]] = True
            if (ndimage.binary_fill_holes(edge) & ~edge).any():
                return f"z={r.z_mm}: the outline encloses pixels but the SEG has no mask there"
            continue
        mask = frames[k[0]]
        rows, cols = r.points[:, 0], r.points[:, 1]
        if mask[rows, cols].any():
            return f"z={r.z_mm}: an edge point lies inside the SEG mask"
        near = ndimage.binary_dilation(mask, np.ones((3, 3), bool))  # the mask plus every pixel touching it
        touching += near[rows, cols].sum()
        swapped += near[cols, rows].sum()
        total += len(rows)
    if total and touching / total < TOUCHING:
        return f"only {touching / total:.0%} of edge points touch the mask"
    points = np.concatenate([r.points for r in rois])
    (r0, c0), (r1, c1) = points.min(axis=0), points.max(axis=0)
    on_diagonal = r0 <= c1 and c0 <= r1  # row range and column range overlap: the swapped copy overlaps the outline
    if total and not on_diagonal and swapped / total > SWAPPED_AT_MOST:
        return f"{swapped / total:.0%} of edge points still touch the mask when x and y are swapped"
    return None


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_outlines_agree_with_idc_seg(scan):
    nodules = [m for m in read_lidc_xml(xml_for(scan)) if m.kind == "nodule"]
    segs = seg_masks(scan)
    assert len(nodules) == sum(len(v) for v in segs.values()), "one SEG per reader per nodule"
    for m in nodules:
        # Labels are only unique within a reader, so the outline must agree with one of the SEGs sharing its label.
        reasons = [disagreement(m, z, frames) for z, frames in segs[m.label]]
        assert None in reasons, f"{m.label}: {reasons}"
