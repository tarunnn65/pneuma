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
from dataclasses import dataclass, field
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
