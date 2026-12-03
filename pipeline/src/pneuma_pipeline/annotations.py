"""Read the radiologists' marks from a LIDC-IDRI XML file, one reader at a time, without grouping.

Each CT has one XML file (top-level tag `LidcReadMessage`) with one `readingSession` per
radiologist. A reader can make three kinds of mark:
- "nodule": a nodule >= 3 mm, outlined on every slice it appears on, usually with 9 ratings;
- "small": a nodule < 3 mm, a single point;
- "non_nodule": a lesion >= 3 mm the reader judged not to be a nodule, a single point.

Coordinates are kept as the XML gives them, except for the axis order:
- z is the slice position in mm (DICOM patient z), plus the slice's SOP instance UID;
- in-plane points are pixel indices in (row, col) order, converted here from the XML's (x, y).
Turning z in mm into a slice index needs the CT volume and happens in a later step.

Malignancy ratings are deliberately dropped: Pneuma never estimates or shows cancer risk.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import ndimage

from pneuma_pipeline.load import CTVolume

RATINGS = ("subtlety", "internalStructure", "calcification", "sphericity",
           "margin", "lobulation", "spiculation", "texture")  # the 9th, malignancy, is never read


@dataclass(frozen=True)
class Roi:
    """One reader's mark on one slice."""

    z_mm: float          # imageZposition: the slice's z in patient space, in mm
    sop_uid: str         # imageSOP_UID: which DICOM slice the mark is on
    inclusion: bool      # True: an outline to fill; False: a hole to cut out of it
    points: np.ndarray   # shape (n, 2), int, pixel (row, col); one point for small and non_nodule


@dataclass(frozen=True)
class Mark:
    reader: int                  # 0..3, order of the readingSession in the file (not the same person across scans)
    label: str                   # the reader's own ID for this mark; never shared between readers
    kind: str                    # "nodule", "small" or "non_nodule"
    rois: list[Roi]
    ratings: dict[str, int] = field(default_factory=dict)  # only for "nodule", and can be empty


def _tag(e: ET.Element) -> str:
    return e.tag.split("}")[-1]  # drop the XML namespace, e.g. "{http://www.nih.gov}roi" -> "roi"


def _child(e: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in e if _tag(c) == name), None)


def _children(e: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in e if _tag(c) == name]


def _text(e: ET.Element, name: str) -> str:
    return (_child(e, name).text or "").strip()


def _roi(e: ET.Element, point_tag: str) -> Roi:
    # The XML stores (x, y) = (column, row). Swap to (row, col) here, once.
    pts = [(int(_text(p, "yCoord")), int(_text(p, "xCoord"))) for p in _children(e, point_tag)]
    inclusion = _child(e, "inclusion")
    return Roi(
        z_mm=float(_text(e, "imageZposition")),
        sop_uid=_text(e, "imageSOP_UID"),
        inclusion=inclusion is None or (inclusion.text or "").strip().upper() == "TRUE",
        points=np.array(pts, dtype=int).reshape(-1, 2),
    )


def read_lidc_xml(path: Path) -> list[Mark]:
    """Every mark of every reader in one CT XML file, in file order. No grouping across readers."""
    root = ET.parse(path).getroot()
    if _tag(root) != "LidcReadMessage":
        raise ValueError(f"{path} is not a CT reading (top-level tag {_tag(root)})")

    marks = []
    for reader, session in enumerate(_children(root, "readingSession")):
        for n in _children(session, "unblindedReadNodule"):
            rois = [_roi(r, "edgeMap") for r in _children(n, "roi")]
            # A nodule < 3 mm is recorded as a single roi holding a single point. Classify by that
            # shape, not by missing ratings: a few >= 3 mm outlines also lack ratings (e.g. 044.xml).
            kind = "small" if len(rois) == 1 and len(rois[0].points) == 1 else "nodule"
            chars = _child(n, "characteristics")
            ratings = {} if kind == "small" or chars is None else {
                _tag(c): int(c.text) for c in chars if _tag(c) in RATINGS and (c.text or "").strip()}
            marks.append(Mark(reader, _text(n, "noduleID"), kind, rois, ratings))
        for n in _children(session, "nonNodule"):
            marks.append(Mark(reader, _text(n, "nonNoduleID"), "non_nodule", [_roi(n, "locus")]))
    return marks


def to_volume(marks: list[Mark], volume: CTVolume) -> list[Mark]:
    """The marks with their pixel positions on the volume's grid. Call it wherever marks meet a volume.

    The XML gives pixels in the image as stored. For a scan stored rotated 180 degrees, the loader reversed
    rows and columns (volume.flipped), so every point moves the same way: (row, col) -> (rows-1-row, cols-1-col).
    read_lidc_xml stays raw, because IDC's SEG files are in the stored orientation too.
    """
    if not volume.flipped:
        return marks
    far = np.array(volume.hu.shape[1:]) - 1
    return [replace(m, rois=[replace(r, points=far - r.points) for r in m.rois]) for m in marks]


def find_ct_xml(series_uid: str, xml_dir: Path) -> Path:
    """The CT reading (LidcReadMessage) for one series. X-ray readings mentioning the same UIDs are skipped."""
    hits = []
    for p in sorted(Path(xml_dir).rglob("*.xml")):
        text = p.read_text(errors="ignore")
        if series_uid in text and "<LidcReadMessage" in text:
            root = ET.fromstring(text)
            header = _child(root, "ResponseHeader")
            if header is not None and _text(header, "SeriesInstanceUid") == series_uid:
                hits.append(p)
    if len(hits) != 1:
        raise ValueError(f"expected one CT XML for series {series_uid}, found {len(hits)}: {hits}")
    return hits[0]


# --- Step C2: one reader's outlines of one nodule -> a voxel mask ---

@dataclass(frozen=True)
class Mask:
    """A nodule mask stored as a small box plus where the box sits in the CT, to save memory.

    A full-size mask of one mark on a 411-slice scan would be about 108 MB; the box is a few KB.
    """

    offset: tuple[int, int, int]   # (z, y, x) voxel of the CT where voxels[0, 0, 0] sits
    voxels: np.ndarray             # bool, shape (nz, ny, nx); empty (0, 0, 0) if nothing was enclosed
    gap_slices: tuple[int, ...]    # slice indices where the traced line has a break, so the fill there may be wrong

    def full(self, shape: tuple[int, int, int]) -> np.ndarray:
        """The mask as a bool array the size of the whole CT."""
        out = np.zeros(shape, bool)
        z, y, x = self.offset
        nz, ny, nx = self.voxels.shape
        out[z:z + nz, y:y + ny, x:x + nx] = self.voxels
        return out


def outline_mask(mark: Mark, volume: CTVolume) -> Mask:
    """The voxels inside one reader's outlines of one nodule (step C2).

    The traced edge pixels are *not* part of the nodule: radiologists drew the line around the
    nodule, and pylidc/IDC treat it the same way, so our masks can be checked against theirs.
    Hole outlines (inclusion False) are cut out together with their own edge, for the same
    reason: the line sits outside the nodule tissue, here inside the hole.

    Pseudocode, per slice the reader drew on (found by the slice's SOP UID, not by z arithmetic):
        edge     = the traced pixels
        enclosed = fill the edge's holes, minus the edge itself      (scipy's binary_fill_holes)
        slice    = union of enclosed regions of outlines - union of filled holes
    then crop the whole stack to its bounding box.
    """
    if mark.kind != "nodule":
        raise ValueError(f"only nodule outlines have an area; {mark.label} is a {mark.kind} mark")
    index = {uid: k for k, uid in enumerate(volume.sop_uids)}
    rows, cols = volume.hu.shape[1:]
    keep: dict[int, np.ndarray] = {}
    cut: dict[int, np.ndarray] = {}
    gaps = set()
    for r in mark.rois:
        k = index[r.sop_uid]
        edge = np.zeros((rows, cols), bool)
        edge[r.points[:, 0], r.points[:, 1]] = True
        filled = ndimage.binary_fill_holes(edge)
        if r.inclusion:
            keep[k] = keep.get(k, np.zeros_like(edge)) | (filled & ~edge)
        else:
            cut[k] = cut.get(k, np.zeros_like(edge)) | filled
        # Consecutive points (and last back to first) should be neighbours. A bigger step is a break
        # in the line, which can make the fill leak away and enclose nothing. Report it, don't patch it.
        steps = np.abs(np.diff(np.vstack([r.points, r.points[:1]]), axis=0)).max(axis=1)
        if (steps > 1).any():
            gaps.add(k)

    stack = {k: keep[k] & ~cut[k] if k in cut else keep[k] for k in keep}
    filled_slices = [k for k, s in stack.items() if s.any()]
    if not filled_slices:
        return Mask((min(keep, default=0), 0, 0), np.zeros((0, 0, 0), bool), tuple(sorted(gaps)))
    z0, z1 = min(filled_slices), max(filled_slices)
    union = np.any([stack[k] for k in filled_slices], axis=0)
    ys, xs = np.nonzero(union)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    voxels = np.zeros((z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1), bool)
    for k in filled_slices:
        voxels[k - z0] = stack[k][y0:y1 + 1, x0:x1 + 1]
    return Mask((z0, int(y0), int(x0)), voxels, tuple(sorted(gaps)))


# --- Step C3: group every reader's marks into lesions ---

POINT_RADIUS_MM = 1.5  # a point mark has no size; a nodule under 3 mm is at most 3 mm across, so half of that


@dataclass(frozen=True)
class Group:
    """One lesion: at most one mark from each reader."""

    marks: tuple[Mark, ...]                  # one per reader, in reader order
    duplicates: tuple[Mark, ...]             # extra copies a reader put on the same spot, merged into their mark
    centre: tuple[float, float, float]       # (z, y, x) in voxels: the mean of the marks' centres


def _centre_and_radius(mark: Mark, volume: CTVolume) -> tuple[np.ndarray, float]:
    """A mark's centre in mm as (z, y, x), and its radius in mm for "closer than the sum of radii"."""
    dz, dy, dx = volume.spacing
    z_of = {uid: volume.origin[0] + k * dz for k, uid in enumerate(volume.sop_uids)}
    to_mm = np.array([dy, dx])
    if mark.kind != "nodule":
        r = mark.rois[0]
        return np.array([z_of[r.sop_uid], *(r.points[0] * to_mm)]), POINT_RADIUS_MM
    mask = outline_mask(mark, volume)
    if mask.voxels.any():
        zz, yy, xx = np.nonzero(mask.voxels)
        z0, y0, x0 = mask.offset
        centre = np.array([volume.origin[0] + (zz + z0).mean() * dz, (yy + y0).mean() * dy, (xx + x0).mean() * dx])
    else:  # an outline so small it encloses nothing: use its edge points
        pts = np.concatenate([r.points for r in mark.rois])
        centre = np.array([np.mean([z_of[r.sop_uid] for r in mark.rois]), *(pts.mean(axis=0) * to_mm)])
    # Half the largest width across any one slice: roughly how LIDC and LUNA16 quote a nodule's diameter.
    widest = max(
        np.max(np.linalg.norm((r.points[:, None] - r.points[None]) * to_mm, axis=-1)) for r in mark.rois if r.inclusion
    )
    return centre, widest / 2


def group_marks(marks: list[Mark], volume: CTVolume) -> list[Group]:
    """Group all readers' marks (every kind) into lesions, at most one mark per reader per lesion (step C3).

    Two marks can be the same lesion if their centres are closer than the sum of their radii, so big
    nodules reach further than small ones. Pseudocode:
        1. Merge duplicates: a reader's point marks of the same kind closer than the sum of radii become one.
           Outlines are never duplicates: a reader's two outlines that close are two neighbouring nodules.
        2. List every pair of marks from *different* readers closer than the sum of radii, closest first.
        3. Start with one group per mark. For each pair in that order, merge the two marks' groups,
           unless that would put two marks from one reader in the same group.
    Step 3 never depends on the arbitrary reader order, but it is greedy: an early merge is never undone.
    It is single linkage: a chain across different readers (1-2 close, 2-3 close, 1-3 far) becomes one
    lesion. I keep that on purpose, since it is usually several readers placing one blurry lesion slightly apart.
    The one-per-reader rule is what keeps one reader's two neighbouring nodules apart.
    """
    geo = [_centre_and_radius(m, volume) for m in marks]
    close = lambda i, j: np.linalg.norm(geo[i][0] - geo[j][0]) < geo[i][1] + geo[j][1]  # noqa: E731
    dist = lambda i, j: float(np.linalg.norm(geo[i][0] - geo[j][0]))  # noqa: E731

    # 1. Duplicates: fold each copy into the earliest mark it is close to (same reader, same kind, points only).
    #    Every real duplicate I found was a non-nodule point 0-2.7 mm from its twin. Applying the rule to
    #    outlines would fold a reader's two neighbouring nodules into one, so outlines are left alone.
    keep, copies = [], {}
    for i, m in enumerate(marks):
        twin = None if m.kind == "nodule" else next(
            (k for k in keep if marks[k].reader == m.reader and marks[k].kind == m.kind and close(k, i)), None)
        if twin is None:
            keep.append(i)
            copies[i] = []
        else:
            copies[twin].append(i)

    # 2 and 3. Closest pairs first, never two marks from one reader in a group. Ties break by mark order.
    group_of = {i: i for i in keep}
    members = {i: [i] for i in keep}
    pairs = sorted((dist(i, j), i, j) for a, i in enumerate(keep) for j in keep[a + 1:]
                   if marks[i].reader != marks[j].reader and close(i, j))
    for _, i, j in pairs:
        gi, gj = group_of[i], group_of[j]
        if gi == gj or {marks[k].reader for k in members[gi]} & {marks[k].reader for k in members[gj]}:
            continue
        for k in members[gj]:
            group_of[k] = gi
        members[gi] += members.pop(gj)

    dz, dy, dx = volume.spacing
    groups = []
    for ids in sorted(members.values()):
        ids = sorted(ids, key=lambda k: marks[k].reader)
        c = np.mean([geo[k][0] for k in ids], axis=0)
        centre = ((c[0] - volume.origin[0]) / dz, c[1] / dy, c[2] / dx)
        groups.append(Group(tuple(marks[k] for k in ids), tuple(marks[d] for k in ids for d in copies[k]),
                            tuple(float(v) for v in centre)))
    return groups


# --- Step C4: the consensus rule -> training labels ---

MIN_READERS = 3  # outlined (>= 3 mm) by at least 3 of 4 readers: the same vote as LUNA16's answer key


@dataclass(frozen=True)
class Lesion:
    id: int                 # instance ID in the label map: 1, 2, 3... feet to head
    readers: int            # how many readers outlined it
    group: Group            # the C3 lesion it came from
    union_fallback: bool    # True if no voxel reached the majority, so the union of outlines was used


@dataclass(frozen=True)
class Labels:
    instances: tuple[Mask, ...]       # instances[i] is the label of lesions[i] (ID i + 1)
    lesions: tuple[Lesion, ...]
    background: tuple[Group, ...]     # lesions that failed the vote: not in the labels, kept for reporting
    shared_voxels: int                # voxels two training nodules both claimed, given to the one with more votes

    def instance_map(self, shape: tuple[int, int, int]) -> np.ndarray:
        """The full (z, y, x) label array nnDetection reads: 0 = background, k = instance k."""
        out = np.zeros(shape, np.uint16)
        for lesion, mask in zip(self.lesions, self.instances):
            out[mask.full(shape)] = lesion.id
        return out


def _box(masks: list[Mask]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.min([m.offset for m in masks], axis=0)
    hi = np.max([np.add(m.offset, m.voxels.shape) for m in masks], axis=0)
    return lo, hi


def _paste(mask: Mask, lo: np.ndarray, shape) -> np.ndarray:
    out = np.zeros(shape, bool)
    z, y, x = np.subtract(mask.offset, lo)
    nz, ny, nx = mask.voxels.shape
    out[z:z + nz, y:y + ny, x:x + nx] = mask.voxels
    return out


def consensus_labels(groups: list[Group], volume: CTVolume) -> Labels:
    """Training labels from the C3 lesions (step C4).

    Pseudocode:
        positives = lesions outlined by at least 3 readers; every other lesion is background
        for each positive: votes = how many of its outlines contain each voxel
                           label  = voxels with votes >= half the outlines (2 of 3, 2 of 4)
                                    or, if that is empty, every outlined voxel (reported)
        number the positives 1, 2, 3... by their centre, feet to head (IDs must be consecutive for nnDetection)
        if two labels claim a voxel, the one with more votes there keeps it; a tie goes to the lower ID
    """
    positives, background = [], []
    for g in groups:
        outlines = [m for m in g.marks if m.kind == "nodule"]
        (positives if len(outlines) >= MIN_READERS else background).append((g, outlines))
    positives.sort(key=lambda p: p[0].centre)

    labels, votes_of, lesions = [], [], []
    for n, (g, outlines) in enumerate(positives, start=1):
        masks = [m for m in (outline_mask(o, volume) for o in outlines) if m.voxels.size]
        lo, hi = _box(masks)
        votes = sum(_paste(m, lo, hi - lo).astype(np.uint8) for m in masks)
        label = votes * 2 >= len(outlines)  # at least half; computed in integers so 1.5 can't round wrongly
        fallback = not label.any()
        if fallback:
            label = votes > 0
        labels.append([lo, label])
        votes_of.append(votes)
        lesions.append(Lesion(n, len(outlines), g, fallback))

    shared = 0
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            (lo_i, a), (lo_j, b) = labels[i], labels[j]
            lo, hi = np.maximum(lo_i, lo_j), np.minimum(lo_i + a.shape, lo_j + b.shape)
            if (hi <= lo).any():
                continue  # boxes don't meet
            si = tuple(slice(s, e) for s, e in zip(lo - lo_i, hi - lo_i))
            sj = tuple(slice(s, e) for s, e in zip(lo - lo_j, hi - lo_j))
            both = a[si] & b[sj]
            if both.any():
                shared += int(both.sum())
                j_wins = both & (votes_of[j][sj] > votes_of[i][si])
                a[si] &= ~j_wins
                b[sj] &= ~(both & ~j_wins)

    instances = tuple(Mask(tuple(int(v) for v in lo), label, ()) for lo, label in labels)
    return Labels(instances, tuple(lesions), tuple(g for g, _ in background), shared)
