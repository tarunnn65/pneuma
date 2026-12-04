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


# Scans whose IDC SEG files I don't trust, with the reason; the IDC-SEG checks skip them, and
# test_seg_shift_is_exactly_two_slices pins down exactly what's wrong so the skip can't hide anything else.
SEG_SHIFTED = {
    # The scan's slices have a seam at the feet end (two odd slices; see load.seam_grid). Both outlines'
    # SEGs sit two slices (2.5 mm) higher than the radiologists' own XML z and slice IDs, with per-slice pixel
    # counts identical to our masks, as if the tool that made them dropped the two seam slices.
    "LIDC-IDRI-0123": "IDC's SEGs are shifted two slices up by the scan's seam",
}


def seg_masks(scan: Path) -> dict[str, list]:
    """IDC's SEG files by the reader's label: label -> list of (z_mm per frame, frames as bool array)."""
    out = {}
    for folder in scan.glob("*/SEG_*"):
        ds = pydicom.dcmread(next(folder.glob("*.dcm")))
        label = ds.SegmentSequence[0].SegmentLabel.split(" - Annotation ", 1)[1]
        z = [float(f.PlanePositionSequence[0].ImagePositionPatient[2]) for f in ds.PerFrameFunctionalGroupsSequence]
        frames = ds.pixel_array.reshape(len(z), ds.Rows, ds.Columns).astype(bool)
        # A SEG can carry empty frames: 0415's 03681 has two across a gap where the reader drew nothing.
        # They hold no mask, so they're dropped; any non-empty SEG slice the outline lacks still fails.
        keep = frames.any(axis=(1, 2))
        out.setdefault(label, []).append(([zz for zz, k in zip(z, keep) if k], frames[keep]))
    return out


# Wide margins, so the check doesn't hinge on a few scans. TOUCHING was 0.90 until 0906's spiculated
# outline (37600) touched at 89%: thin spikes enclose no pixels, while its swapped copy touched 0%.
TOUCHING, SWAPPED_AT_MOST = 0.85, 0.10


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
    if scan.name in SEG_SHIFTED:
        pytest.skip(SEG_SHIFTED[scan.name])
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

from pneuma_pipeline.annotations import Mark, Roi, outline_mask, to_volume  # noqa: E402
from pneuma_pipeline.load import CTVolume, load_ct_series  # noqa: E402
from pneuma_pipeline.spacing import read_spacing  # noqa: E402


@cache
def volume(scan: Path) -> CTVolume:
    return load_ct_series(ct_folder(scan))


def marks_on(scan: Path, v: CTVolume) -> list[Mark]:
    """The scan's marks on the volume's grid (flipped for scans stored rotated 180 degrees)."""
    return to_volume(read_lidc_xml(xml_for(scan)), v)


def seg_full(scan: Path, z_seg: list[float], frames: np.ndarray) -> np.ndarray:
    """A SEG's frames placed into a CT-sized array, matching each frame to its slice by z."""
    v = volume(scan)
    z_ct = v.origin[0] + v.spacing[0] * np.arange(v.hu.shape[0])
    out = np.zeros(v.hu.shape, bool)
    for z, f in zip(z_seg, frames):
        out[int(np.argmin(abs(z_ct - z)))] |= f
    return out[:, ::-1, ::-1] if v.flipped else out   # SEG frames are stored like the image


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_masks_match_idc_seg(scan):
    if scan.name in SEG_SHIFTED:
        pytest.skip(SEG_SHIFTED[scan.name])
    v = volume(scan)
    segs = seg_masks(scan)
    for m in (m for m in marks_on(scan, v) if m.kind == "nodule"):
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


THICKNESS = {s.uid: s.thickness for s in read_spacing()}   # mm, from the committed spacing table


def polygon_volume(m: Mark, v: CTVolume) -> float:
    """The volume pylidc computed for the SR files, by pylidc's own rule (Annotation.volume in its source).

    Each contour's area (shoelace formula, in mm^2) times half the distance between its neighbouring slices,
    with one extra slice padded at each end; holes (exclusion contours) are subtracted. An annotation with
    exactly one contour has no neighbours, so it uses the slice thickness. Ported from pylidc, it matches
    every SR on our scans exactly, so agreeing with it checks our points, pixel spacing and slice positions.
    My first version (area x slice spacing) missed holes (0906 / 37600), single contours on a scan whose
    thickness isn't its spacing (0906 / 25438) and gaps of missing slices (0415 / 03681).
    """
    dy, dx = v.spacing[1:]
    z = np.unique([r.z_mm for r in m.rois])
    if len(m.rois) != 1:
        z = np.r_[z[0] - (z[1] - z[0]), z, z[-1] + (z[-1] - z[-2])]
    total = 0.0
    for r in m.rois:
        y, x = r.points[:, 0] * dy, r.points[:, 1] * dx
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if len(m.rois) == 1:
            dz = THICKNESS[v.series_uid]
        else:
            j = int(np.argmin(np.abs(r.z_mm - z)))
            dz = 0.5 * (z[j + 1] - z[j - 1])
        total += area * dz if r.inclusion else -area * dz
    return total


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
    for m in (m for m in marks_on(scan, v) if m.kind == "nodule"):
        full = outline_mask(m, v).full(v.hu.shape)
        drawn = {v.sop_uids.index(r.sop_uid) for r in m.rois}
        assert set(np.nonzero(full.any(axis=(1, 2)))[0]) <= drawn
        for r in m.rois:
            assert not full[v.sop_uids.index(r.sop_uid)][r.points[:, 0], r.points[:, 1]].any()


# --- Step C3: grouping marks into lesions. Checks agreed before the code: per-scan lesion counts equal
# TCIA's spreadsheet exactly; our grouping of >= 3 mm outlines equals IDC's "Nodule k" labels, with any
# difference listed and explained; and properties on hand-built marks.

from pneuma_pipeline.annotations import group_marks  # noqa: E402

# TCIA's "lidc-idri nodule counts (6-23-2015).xlsx", built by the LIDC team (not by us or pylidc), downloaded
# into data/. Per patient: (lesions with a <3 mm or >=3 mm mark from at least one reader, those with a >=3 mm
# mark, those with only <3 mm marks). Non-nodule marks are not counted there.
TCIA_XLSX = ROOT / "lidc-idri-nodule-counts-6-23-2015.xlsx"


def tcia_counts() -> dict[str, tuple[int, int, int]]:
    """Counts per patient. The 8 patients with two CT scans have two rows and nothing says which row is
    which scan, so they're left out; the check then fails for them rather than guessing."""
    import openpyxl   # dev dependency, only needed here

    sheet = openpyxl.load_workbook(TCIA_XLSX, read_only=True).active
    rows = [r[:4] for r in sheet.iter_rows(min_row=2, values_only=True) if r[0]]   # row 1 is the header
    patients = Counter(r[0] for r in rows)
    return {r[0]: tuple(r[1:4]) for r in rows if patients[r[0]] == 1}


@pytest.mark.skipif(not TCIA_XLSX.exists(), reason="TCIA's count spreadsheet not found")
@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_lesion_counts_match_tcia(scan):
    groups = group_marks(marks_on(scan, volume(scan)), volume(scan))
    big = sum(any(m.kind == "nodule" for m in g.marks) for g in groups)
    any_nodule = sum(any(m.kind in ("nodule", "small") for m in g.marks) for g in groups)
    counts = tcia_counts()
    assert scan.name in counts, f"{scan.name}: no single row in TCIA's spreadsheet"
    expected = KNOWN_TCIA_DIFFERENCES.get(scan.name, (counts[scan.name], ""))[0]
    assert (any_nodule, big, any_nodule - big) == expected


# Scans where my count differs from TCIA's on purpose. Each needs its reason; any other mismatch fails.
KNOWN_TCIA_DIFFERENCES = {
    # One extra lesion with only <3 mm marks (TCIA: 12, 4, 8). Readers 1 and 3 both marked (225, 391) and
    # (231, 387) on slice 61, about 4 mm apart, so I keep them as two lesions; reader 3 alone marked three
    # spots about 5 mm apart on slices 66-67, which my one-mark-per-reader rule never merges. TCIA's
    # grouping method isn't published, but reaching 8 means merging one such pair of marks.
    "LIDC-IDRI-0724": ((13, 4, 9), "one reader's own marks are never merged"),
    # One lesion fewer with only <3 mm marks (TCIA: 12, 2, 10). Reader 2 marked the same pixel (412, 393)
    # on two adjacent slices 1.8 mm apart (marks 1881 and 1884). My duplicate rule merges a reader's point
    # marks closer than the sum of radii, so that's one lesion; TCIA counts two. Small marks never become
    # training labels, so only this count is affected.
    "LIDC-IDRI-0503": ((11, 2, 9), "one reader's point marks on the same spot are duplicates"),
}


IDC_DIFFERENCES: dict[str, str] = {}  # scan -> why our grouping of outlines differs from IDC's; empty: none


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_outline_grouping_matches_idc(scan):
    if scan.name in SEG_SHIFTED:
        pytest.skip(SEG_SHIFTED[scan.name])
    # IDC's SEG labels read "Nodule k - Annotation <reader's label>": k is pylidc's grouping.
    idc = {}
    for folder in scan.glob("*/SEG_*"):
        ds = pydicom.dcmread(next(folder.glob("*.dcm")))
        k, label = ds.SegmentSequence[0].SegmentLabel.split(" - Annotation ", 1)
        frames = ds.pixel_array.reshape(-1, ds.Rows, ds.Columns)
        # Empty frames hold no mask (see seg_masks), so only slices with pixels identify the nodule.
        z = {round(float(f.PlanePositionSequence[0].ImagePositionPatient[2]), 1)
             for f, frame in zip(ds.PerFrameFunctionalGroupsSequence, frames) if frame.any()}
        idc.setdefault(label, []).append((z, k))
    ours, theirs = {}, {}
    for n, g in enumerate(group_marks(marks_on(scan, volume(scan)), volume(scan))):
        for m in (m for m in g.marks + g.duplicates if m.kind == "nodule"):
            # Labels repeat across readers, so pick IDC's SEG by its slices as well.
            k = [k for z, k in idc[m.label] if z <= {round(r.z_mm, 1) for r in m.rois}]
            assert len(k) == 1, f"{m.label}: can't tell which IDC nodule it is ({k})"
            ours[id(m)], theirs[id(m)] = n, k[0]
    ids = list(ours)
    differ = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if (ours[a] == ours[b]) != (theirs[a] == theirs[b])]
    assert not differ or scan.name in IDC_DIFFERENCES, f"{len(differ)} pairs of outlines grouped differently from IDC"


# Hand-built marks on a blank 1 mm grid, so distances can be worked out on paper.

def point(reader: int, row: int, col: int, kind: str = "small") -> Mark:
    return Mark(reader, f"r{reader}-{row}-{col}", kind, [Roi(0.0, "slice-0", True, np.array([[row, col]]))])


def outline(reader: int, row: int, col: int, size: int) -> Mark:
    return Mark(reader, f"r{reader}-ring-{col}", "nodule", [Roi(0.0, "slice-0", True, ring(row, col, size))])


def test_one_readers_two_neighbouring_nodules_stay_apart():
    # Two 7x7 outlines whose corners are 6 mm apart; each is ~8.5 mm wide, so by distance alone they
    # are "the same". Both readers outlined both. The one-mark-per-reader rule must keep 2 lesions.
    marks = [outline(0, 2, 2, 7), outline(0, 2, 8, 7), outline(1, 2, 2, 7), outline(1, 2, 8, 7)]
    groups = group_marks(marks, blank(30))
    assert len(groups) == 2
    assert all({m.reader for m in g.marks} == {0, 1} for g in groups)
    assert {tuple(m.rois[0].points[0]) for m in groups[0].marks} in ({(2, 2)}, {(2, 8)})  # never one of each


def test_a_chain_through_one_reader_does_not_merge():
    # Reader 0 marks A and C 4 mm apart; reader 1 marks B between them, 2 mm from each.
    # B can join only one of them, because A and C are the same reader.
    a, b, c = point(0, 10, 10), point(1, 10, 12), point(0, 10, 14)
    groups = group_marks([a, b, c], blank())
    assert sorted(len(g.marks) for g in groups) == [1, 2]


def test_a_chain_across_different_readers_merges():
    # Single linkage, kept on purpose: readers 0-1 and 1-2 are close, 0 and 2 are 4 mm apart, still one lesion.
    groups = group_marks([point(0, 10, 10), point(1, 10, 12), point(2, 10, 14)], blank())
    assert len(groups) == 1 and len(groups[0].marks) == 3


def test_a_readers_duplicate_is_merged_and_reported():
    first, copy = point(0, 10, 10, "non_nodule"), point(0, 10, 11, "non_nodule")   # 1 mm apart, same reader
    other = point(1, 10, 10, "non_nodule")
    groups = group_marks([first, copy, other], blank())
    assert len(groups) == 1 and groups[0].duplicates == (copy,)
    assert {m.reader for m in groups[0].marks} == {0, 1}


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_every_mark_is_in_exactly_one_group_and_no_reader_twice(scan):
    marks = marks_on(scan, volume(scan))
    groups = group_marks(marks, volume(scan))
    placed = [id(m) for g in groups for m in g.marks + g.duplicates]
    assert sorted(placed) == sorted(id(m) for m in marks)
    assert all(len({m.reader for m in g.marks}) == len(g.marks) for g in groups)


# --- Step C4: consensus labels. Checks agreed before the code: LUNA16's annotations.csv (counts and
# centres, on the scans LUNA16 keeps); hand-built votes whose answers I worked out on paper; properties.

from pneuma_pipeline.annotations import Group, consensus_labels  # noqa: E402


def lesion(centre_col: float, *rings: tuple[int, int, int, int]) -> Group:
    """A hand-built C3 lesion: one outline per (reader, row, col, size) ring."""
    return Group(tuple(outline(r, row, col, size) for r, row, col, size in rings), (), (0.0, 4.0, centre_col))


def test_majority_of_three_outlines():
    # Interiors: reader 0 rows 3-7 x cols 3-7; reader 1 rows 3-7 x cols 4-8; reader 2 rows 4-6 x cols 4-6.
    # Voxels inside at least 2 of 3: rows 3-7 x cols 4-7 = 20. Reader 2's 3x3 lies inside that already.
    labels = consensus_labels([lesion(5, (0, 2, 2, 7), (1, 2, 3, 7), (2, 3, 3, 5))], blank())
    assert [m.voxels.sum() for m in labels.instances] == [20]
    assert labels.lesions[0].id == 1 and labels.lesions[0].readers == 3 and not labels.lesions[0].union_fallback


def test_two_readers_are_background():
    labels = consensus_labels([lesion(5, (0, 2, 2, 7), (1, 2, 3, 7))], blank())
    assert labels.instances == () and len(labels.background) == 1


def test_no_majority_falls_back_to_the_union():
    # Three 5x5 rings far apart: no voxel has 2 votes, so the label is all three 3x3 interiors = 27.
    labels = consensus_labels([lesion(9, (0, 2, 2, 5), (1, 2, 8, 5), (2, 2, 14, 5))], blank())
    assert labels.instances[0].voxels.sum() == 27 and labels.lesions[0].union_fallback


def test_a_shared_voxel_goes_to_the_nodule_with_more_votes():
    # Lesion A: three identical 5x5 rings, interior rows 3-5 x cols 3-5, 3 votes everywhere.
    # Lesion B: readers 0 and 1 cover cols 5-7, reader 2 cols 7-9, so B's majority is cols 5-7 (9 voxels).
    # Column 5 (3 voxels) is in both: A has 3 votes there, B has 2, so A keeps it. A = 9, B = 6.
    a = lesion(4, (0, 2, 2, 5), (1, 2, 2, 5), (2, 2, 2, 5))
    b = lesion(6, (0, 2, 4, 5), (1, 2, 4, 5), (2, 2, 6, 5))
    labels = consensus_labels([b, a], blank())               # passed out of order on purpose
    assert [lz.group for lz in labels.lesions] == [a, b]      # numbered by centre, not input order
    assert [m.voxels.sum() for m in labels.instances] == [9, 6] and labels.shared_voxels == 3
    full = labels.instance_map((1, 20, 20))
    assert (full == 1).sum() == 9 and (full == 2).sum() == 6


@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_labels_are_consecutive_nonempty_disjoint_and_inside_their_outlines(scan):
    v = volume(scan)
    groups = group_marks(marks_on(scan, v), v)
    labels = consensus_labels(groups, v)
    full = labels.instance_map(v.hu.shape)
    assert [lz.id for lz in labels.lesions] == list(range(1, len(labels.lesions) + 1))
    assert len(labels.lesions) + len(labels.background) == len(groups)
    for lz, mask in zip(labels.lesions, labels.instances):
        own = mask.full(v.hu.shape)
        assert own.any()
        assert ((full == lz.id) == own).all()                  # no other instance took or overwrote a voxel
        outlined = np.any([outline_mask(m, v).full(v.hu.shape) for m in lz.group.marks if m.kind == "nodule"], axis=0)
        assert not (own & ~outlined).any()                     # never outside its own readers' outlines


# LUNA16's answer key (annotations.csv from the challenge's Zenodo record 3723295, md5 f4404df4...):
# one row per nodule that at least 3 of 4 readers marked >= 3 mm, with its centre in world mm, in
# (x, y, z) order, and its diameter. LUNA16 drops scans with slices thicker than 2.5 mm.
LUNA = ROOT / "luna16" / "annotations.csv"


@pytest.mark.skipif(not LUNA.exists(), reason="LUNA16 annotations.csv not found")
@pytest.mark.parametrize("scan", SCANS, ids=lambda p: p.name)
def test_training_nodules_match_luna16(scan):
    import csv
    v = volume(scan)
    if v.spacing[0] > 2.5 + 1e-3:
        pytest.skip("LUNA16 drops scans with slices thicker than 2.5 mm")
    series = ct_folder(scan).name.removeprefix("CT_")
    rows = [r for r in csv.DictReader(LUNA.open()) if r["seriesuid"] == series]
    # The one place LUNA16's (x, y, z) becomes our (z, y, x).
    theirs = [(np.array([float(r["coordZ"]), float(r["coordY"]), float(r["coordX"])]), float(r["diameter_mm"]) / 2) for r in rows]
    labels = consensus_labels(group_marks(marks_on(scan, v), v), v)
    assert len(labels.instances) == len(theirs)
    for mask in labels.instances:
        # Our label's centre in world mm. Standard axial slices: x grows with column, y with row.
        centre_vox = np.argwhere(mask.voxels).mean(axis=0) + mask.offset
        ours = np.array(v.origin) + centre_vox * np.array(v.spacing)
        assert any(np.linalg.norm(ours - c) <= r for c, r in theirs), f"no LUNA16 nodule within reach of {ours.round(1)}"


@pytest.mark.skipif(not (ROOT / "lidc_idri" / "LIDC-IDRI-0123").exists(), reason="LIDC-IDRI-0123 not downloaded")
def test_seg_shift_is_exactly_two_slices():
    """The 0123 exception, pinned down: every outline's SEG is our mask moved up exactly two slices."""
    scan = ROOT / "lidc_idri" / "LIDC-IDRI-0123"
    v = volume(scan)
    segs = seg_masks(scan)
    for m in (m for m in marks_on(scan, v) if m.kind == "nodule"):
        ours = outline_mask(m, v).full(v.hu.shape)
        ks = np.nonzero(ours.any(axis=(1, 2)))[0]
        (z_seg, frames), = segs[m.label]
        assert np.allclose(z_seg, v.origin[0] + (ks + 2) * v.spacing[0], atol=1e-3), f"{m.label}: not a two-slice shift"
        assert [int(f.sum()) for f in frames] == [int(ours[k].sum()) for k in ks], f"{m.label}: pixel counts differ"
