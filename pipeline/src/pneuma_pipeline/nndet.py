"""Write scans and their consensus labels in nnDetection's input format (step C5).

Layout, from nnDetection's README:
    Task100_Pneuma/
        dataset.json
        raw_splitted/imagesTr/<case>_0000.nii.gz   the CT ("_0000" = modality 0)
        raw_splitted/labelsTr/<case>.nii.gz        instance map: 0 = background, 1..n = nodules
        raw_splitted/labelsTr/<case>.json          {"instances": {"1": 0, ...}}: every nodule is class 0

NIfTI keeps the whole volume in one file, plus a header saying where it sits in the patient. I write it
with SimpleITK because nnDetection reads and writes with SimpleITK too, and SimpleITK works in DICOM's
own patient coordinates (LPS: x to the patient's left, y to the back, z to the head), so no axis flips
are needed. Its arrays are (z, y, x) like ours, but its spacing and origin are (x, y, z): that reversal
happens in `_image`, and nowhere else.

Run from the repo root:
    uv run python -m pneuma_pipeline.nndet                               # writes data/nndet/Task100_Pneuma
    uv run python -m pneuma_pipeline.nndet --out /workspace/nndet/data   # on the pod: straight into $det_data
"""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from pneuma_pipeline.annotations import consensus_labels, find_ct_xml, group_marks, read_lidc_xml, to_volume
from pneuma_pipeline.load import CTVolume, load_ct_series
from pneuma_pipeline.spacing import luna16_subsets, read_spacing

TASK = "Task100_Pneuma"     # 100 keeps clear of nnDetection's own task numbers (its LUNA16 task is 016)
AXIAL = (1, 0, 0, 0, 1, 0, 0, 0, 1)  # direction cosines of a standard axial scan: array axes = patient axes


def _image(array: np.ndarray, volume: CTVolume) -> sitk.Image:
    """A SimpleITK image of a (z, y, x) array, placed exactly where the CT sits in the patient."""
    image = sitk.GetImageFromArray(array)          # SimpleITK reads a (z, y, x) array as x fastest
    image.SetSpacing(tuple(float(s) for s in volume.spacing[::-1]))   # our (z, y, x) -> its (x, y, z)
    image.SetOrigin(tuple(float(o) for o in volume.origin[::-1]))
    image.SetDirection(AXIAL)
    return image


def write_case(volume: CTVolume, instance_map: np.ndarray, n_instances: int, case_id: str, task_dir: Path) -> None:
    """Write one case: the CT as float32 HU, its instance map, and the instance-to-class JSON."""
    if instance_map.shape != volume.hu.shape:
        raise ValueError(f"{case_id}: labels {instance_map.shape} don't match the CT {volume.hu.shape}")
    images, labels = task_dir / "raw_splitted" / "imagesTr", task_dir / "raw_splitted" / "labelsTr"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(_image(volume.hu.astype(np.float32), volume), images / f"{case_id}_0000.nii.gz", useCompression=True)
    sitk.WriteImage(_image(instance_map, volume), labels / f"{case_id}.nii.gz", useCompression=True)
    instances = {str(k): 0 for k in range(1, n_instances + 1)}   # one class: every nodule is class 0
    (labels / f"{case_id}.json").write_text(json.dumps({"instances": instances}, indent=2))


def write_dataset_json(task_dir: Path) -> None:
    """The task description, with the same fields nnDetection's own LUNA16 script writes."""
    meta = {"name": "Pneuma", "task": TASK, "target_class": None, "test_labels": False,
            "labels": {"0": "nodule"}, "modalities": {"0": "CT"}, "dim": 3}
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "dataset.json").write_text(json.dumps(meta, indent=2))


def case_ids(patient_dir: Path) -> list[tuple[str, Path]]:
    """(case ID, CT folder) for each CT of one patient: <patient>_s0, _s1... in series UID order.

    8 LIDC patients have two CT scans, so the patient ID alone could collide.
    """
    cts = sorted(patient_dir.glob("*/CT_*"), key=lambda p: p.name)
    return [(f"{patient_dir.name}_s{n}", ct) for n, ct in enumerate(cts)]


def export(scans_dir: Path, xml_dir: Path, task_dir: Path) -> list[str]:
    """Run steps C1-C4 on every LUNA16-eligible scan and write the nnDetection task. Returns the cases written.

    A scan is eligible if it's in LUNA16's own list of 888 (spacing.luna16_subsets), so training and evaluation
    use exactly LUNA16's scans. (The published thickness rule gives 888 too, but swaps one scan: see eligible.)
    """
    table = {s.uid: s for s in read_spacing()}
    luna16 = set(luna16_subsets())
    write_dataset_json(task_dir)
    written = []
    for patient in sorted(p for p in Path(scans_dir).iterdir() if p.is_dir()):
        for case_id, ct in case_ids(patient):
            uid = ct.name.removeprefix("CT_")
            if uid not in luna16:   # checked before loading, so skipped scans cost nothing
                why = f"not in LUNA16 ({table[uid].thickness:g} mm slices)" if uid in table else "not in the spacing table"
                print(f"{case_id}: skipped, {why}")
                continue
            volume = load_ct_series(ct)
            marks = to_volume(read_lidc_xml(find_ct_xml(uid, xml_dir)), volume)
            labels = consensus_labels(group_marks(marks, volume), volume)
            write_case(volume, labels.instance_map(volume.hu.shape), len(labels.instances), case_id, task_dir)
            written.append(case_id)
            print(f"{case_id}: {len(labels.instances)} nodules, {len(labels.background)} background lesions")
    return written


def main() -> None:
    # --out lets the Runpod pod write straight into nnDetection's own data folder ($det_data)
    parser = argparse.ArgumentParser(description="Write the LUNA16-eligible scans as an nnDetection task.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder with lidc_idri/ and lidc_xml/")
    parser.add_argument("--out", type=Path, default=Path("data/nndet"), help=f"folder to write {TASK}/ into")
    args = parser.parse_args()
    cases = export(args.data / "lidc_idri", args.data / "lidc_xml", args.out / TASK)
    print(f"wrote {len(cases)} cases to {args.out / TASK}")


if __name__ == "__main__":
    main()
