"""Checks for the nnDetection export (step C5). They need the local scans, XML and LUNA16 CSV in data/.

Acceptance checks, agreed before the code:
  1. LUNA16 via nibabel: read the label files back with nibabel (a separate code base from SimpleITK,
     which wrote them), turn each nodule's centre into patient mm through nibabel's own affine, and it
     must land within LUNA16's radius of a LUNA16 centre. A flipped, swapped or shifted axis fails here;
  2. round trip: the CT and label map read back equal what the pipeline produced, voxel for voxel, and
     the JSON files say exactly what nnDetection's README asks for.
"""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pneuma_pipeline.annotations import consensus_labels, find_ct_xml, group_marks, read_lidc_xml, to_volume
from pneuma_pipeline.load import load_ct_series
from pneuma_pipeline.nndet import TASK, case_ids, export

DATA = Path(__file__).parents[2] / "data"
LUNA = DATA / "luna16" / "annotations.csv"
pytestmark = pytest.mark.skipif(not (DATA / "lidc_idri").exists() or not LUNA.exists(), reason="local data not found")

CASES = [f"LIDC-IDRI-{n:04d}_s0" for n in (1, 33, 69, 123, 142, 188, 195, 199, 316, 352, 403, 415, 485, 503,
                                            668, 781, 782, 792, 906, 978, 996)]  # the 21 local scans in LUNA16


@pytest.fixture(scope="module")
def task(tmp_path_factory) -> Path:
    task_dir = tmp_path_factory.mktemp("nndet") / TASK
    assert export(DATA / "lidc_idri", DATA / "lidc_xml", task_dir) == CASES   # 0691, 0724, 0957 skipped
    return task_dir


def ct_of(case: str) -> Path:
    patient = case.rsplit("_", 1)[0]
    return dict(case_ids(DATA / "lidc_idri" / patient))[case]


def as_zyx(path: Path) -> np.ndarray:
    """A NIfTI read by nibabel, whose arrays are (x, y, z), turned into our (z, y, x)."""
    return np.asarray(nib.load(path).dataobj).transpose(2, 1, 0)


@pytest.mark.parametrize("case", CASES)
def test_round_trip(task, case):
    raw = task / "raw_splitted"
    volume = load_ct_series(ct_of(case))
    ct = as_zyx(raw / "imagesTr" / f"{case}_0000.nii.gz")
    assert ct.dtype == np.float32 and np.array_equal(ct, volume.hu)
    marks = to_volume(read_lidc_xml(find_ct_xml(ct_of(case).name.removeprefix("CT_"), DATA / "lidc_xml")), volume)
    expected = consensus_labels(group_marks(marks, volume), volume).instance_map(volume.hu.shape)
    labels = as_zyx(raw / "labelsTr" / f"{case}.nii.gz")
    assert np.array_equal(labels, expected)
    instances = json.loads((raw / "labelsTr" / f"{case}.json").read_text())["instances"]
    ids = sorted(int(k) for k in instances)
    assert ids == sorted(set(np.unique(labels)) - {0}) == list(range(1, len(ids) + 1))
    assert set(instances.values()) <= {0}                      # every nodule is class 0


def test_dataset_json(task):
    meta = json.loads((task / "dataset.json").read_text())
    assert meta == {"name": "Pneuma", "task": TASK, "target_class": None, "test_labels": False,
                    "labels": {"0": "nodule"}, "modalities": {"0": "CT"}, "dim": 3}


@pytest.mark.parametrize("case", CASES)
def test_nodules_land_on_luna16_centres_via_nibabel(task, case):
    image = nib.load(task / "raw_splitted" / "labelsTr" / f"{case}.nii.gz")
    labels = np.asarray(image.dataobj)                          # nibabel order: (x, y, z) indices
    series = ct_of(case).name.removeprefix("CT_")
    luna = [(np.array([float(r["coordX"]), float(r["coordY"]), float(r["coordZ"])]), float(r["diameter_mm"]) / 2)
            for r in csv.DictReader(LUNA.open()) if r["seriesuid"] == series]
    ids = sorted(set(np.unique(labels)) - {0})
    assert len(ids) == len(luna)
    for k in ids:
        centre_ijk = np.argwhere(labels == k).mean(axis=0)
        ras = nib.affines.apply_affine(image.affine, centre_ijk)    # nibabel's world: RAS (x right, y front)
        lps = ras * [-1, -1, 1]                                      # LUNA16, like DICOM: LPS (x left, y back)
        assert any(np.linalg.norm(lps - c) <= r for c, r in luna), f"nodule {k} at {lps.round(1)} mm has no LUNA16 match"
