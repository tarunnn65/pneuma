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


# --- Step C2: outline masks. Checks agreed before the code: Dice >= 0.99 against IDC's SEG per
# outline (gap slices reported, not counted); our polygon volume within 0.1% of the SR volume;
# and properties on hand-built outlines whose answer I can count on paper.

from functools import cache  # noqa: E402

from pneuma_pipeline.annotations import Mark, Roi, outline_mask  # noqa: E402
from pneuma_pipeline.load import CTVolume, load_ct_series  # noqa: E402


@cache
def volume(scan: Path) -> CTVolume:
    return load_ct_series(ct_folder(scan))


def seg_full(scan: Path, z_seg: list[float], frames: np.ndarray) -> np.ndarray:
    """A SEG's frames placed into a CT-sized array, matching each frame to its slice by z."""
    v = volume(scan)
    z_ct = v.origin[0] + v.spacing[0] * np.arange(v.hu.shape[0])
    out = np.zeros(v.hu.shape, bool)
    for z, f in zip(z_seg, frames):
        out[int(np.argmin(abs(z_ct - z)))] |= f
    return out


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_masks_match_idc_seg(scan):
    v = volume(scan)
    segs = seg_masks(scan)
    for m in (m for m in read_lidc_xml(xml_for(scan)) if m.kind == "nodule"):
        mask = outline_mask(m, v)
        ours = mask.full(v.hu.shape)
        counted = np.ones(v.hu.shape[0], bool)
        counted[list(mask.gap_slices)] = False   # slices with a break in the traced line: reported, not counted
        dices = []
        for z_seg, frames in segs[m.label]:      # labels repeat across readers: take the best-matching SEG
            theirs = seg_full(scan, z_seg, frames)
            a, b = ours[counted], theirs[counted]
            dices.append(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
        assert max(dices) >= 0.99, f"{m.label}: Dice {max(dices):.4f} (gap slices {mask.gap_slices})"


def sr_volumes(scan: Path) -> dict[str, list[float]]:
    """pylidc's volume in mm3 from each IDC SR file, by the reader's label."""
    def find(items, name):
        for it in items:
            if "ConceptNameCodeSequence" in it and it.ConceptNameCodeSequence[0].CodeMeaning == name:
                yield it
            if "ContentSequence" in it:
                yield from find(it.ContentSequence, name)
    out = {}
    for folder in scan.glob("*/SR_*"):
        ds = pydicom.dcmread(next(folder.glob("*.dcm")))
        label = ds.SeriesDescription.split(" - Annotation ", 1)[1].removesuffix(" evaluations")
        vol = next(find(ds.ContentSequence, "Volume"))
        out.setdefault(label, []).append(float(vol.MeasuredValueSequence[0].NumericValue))
    return out


def polygon_volume(m: Mark, v: CTVolume) -> float:
    """Area of the polygon through each outline's edge points (shoelace formula), x pixel size x slice spacing.

    This is how pylidc measured the SR volume (it equals 7869.4 mm3 exactly on 0001 reader 1), so
    agreeing with it checks our points, pixel spacing and slice spacing against pylidc's own numbers.
    """
    dz, dy, dx = v.spacing
    area = 0.0
    for r in (r for r in m.rois if r.inclusion):
        y, x = r.points[:, 0].astype(float), r.points[:, 1].astype(float)
        area += 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return area * dy * dx * dz


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_polygon_volume_matches_sr(scan):
    v = volume(scan)
    srs = sr_volumes(scan)
    for m in (m for m in read_lidc_xml(xml_for(scan)) if m.kind == "nodule"):
        ours = polygon_volume(m, v)
        errors = [abs(ours - s) / s for s in srs[m.label]]
        assert min(errors) <= 0.001, f"{m.label}: ours {ours:.1f} mm3 vs SR {srs[m.label]}"


# Hand-built outlines on a blank 1-slice "CT", so every expected count can be worked out by hand.

def ring(r0: int, c0: int, size: int) -> np.ndarray:
    """Edge points of a size x size square, walked round in order, top-left corner at (r0, c0)."""
    s = size - 1
    path = [(0, c) for c in range(s)] + [(r, s) for r in range(s)] + [(s, c) for c in range(s, 0, -1)] + [(r, 0) for r in range(s, 0, -1)]
    return np.array(path) + [r0, c0]


def blank(rows: int = 20) -> CTVolume:
    return CTVolume(np.zeros((1, rows, rows), np.float32), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), "test", ("slice-0",))


def nodule(*rois: tuple[np.ndarray, bool]) -> Mark:
    return Mark(0, "test", "nodule", [Roi(0.0, "slice-0", inc, pts) for pts, inc in rois])


def test_square_outline_keeps_only_the_inside():
    mask = outline_mask(nodule((ring(2, 3, 5), True)), blank())
    assert mask.voxels.sum() == 9                      # a 5x5 ring encloses 3x3
    assert mask.offset == (0, 3, 4) and mask.voxels.shape == (1, 3, 3)
    assert not mask.full((1, 20, 20))[0][tuple(ring(2, 3, 5).T)].any()   # no edge pixel is in the mask
    assert mask.gap_slices == ()


def test_hole_is_cut_out_with_its_edge():
    mask = outline_mask(nodule((ring(2, 2, 11), True), (ring(5, 5, 5), False)), blank())
    assert mask.voxels.sum() == 9 * 9 - 5 * 5          # inside 9x9, minus the whole 5x5 hole including its line


def test_a_break_in_the_line_is_reported():
    broken = np.delete(ring(2, 3, 5), 5, axis=0)       # drop one edge point: the walk now jumps 2 px
    mask = outline_mask(nodule((broken, True)), blank())
    assert mask.gap_slices == (0,)


def test_points_have_no_area():
    point = Mark(0, "p", "small", [Roi(0.0, "slice-0", True, np.array([[5, 5]]))])
    with pytest.raises(ValueError):
        outline_mask(point, blank())


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_masks_lie_only_on_drawn_slices_and_never_on_the_line(scan):
    v = volume(scan)
    for m in (m for m in read_lidc_xml(xml_for(scan)) if m.kind == "nodule"):
        full = outline_mask(m, v).full(v.hu.shape)
        drawn = {v.sop_uids.index(r.sop_uid) for r in m.rois}
        assert set(np.nonzero(full.any(axis=(1, 2)))[0]) <= drawn
        for r in m.rois:
            assert not full[v.sop_uids.index(r.sop_uid)][r.points[:, 0], r.points[:, 1]].any()
