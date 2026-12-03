"""A fingerprint of an nnDetection task, to compare the copy built on a pod with the one on my Mac (step E2).

    uv run python training/manifest.py data/nndet/Task100_Pneuma > manifest.json

For each case: SHA-256 of the decoded CT and label arrays (dtype, shape and bytes), their spacing, origin and
direction, and the instance JSON. It hashes what's inside the .nii.gz files rather than the files themselves,
because gzip can store a timestamp, so identical data compressed on two machines needn't be identical bytes.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def fingerprint(path: Path) -> dict:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    digest = hashlib.sha256(f"{array.dtype} {array.shape}".encode() + np.ascontiguousarray(array).tobytes())
    return {"sha256": digest.hexdigest(), "spacing": image.GetSpacing(), "origin": image.GetOrigin(),
            "direction": image.GetDirection()}


def manifest(task_dir: Path) -> dict:
    raw = task_dir / "raw_splitted"
    cases = {}
    for label in sorted((raw / "labelsTr").glob("*.nii.gz")):
        case = label.name.removesuffix(".nii.gz")
        cases[case] = {"image": fingerprint(raw / "imagesTr" / f"{case}_0000.nii.gz"),
                       "label": fingerprint(label),
                       "instances": json.loads((raw / "labelsTr" / f"{case}.json").read_text())["instances"]}
    return {"cases": cases, "n_cases": len(cases), "n_nodules": sum(len(c["instances"]) for c in cases.values()),
            "dataset": json.loads((task_dir / "dataset.json").read_text())}


if __name__ == "__main__":
    print(json.dumps(manifest(Path(sys.argv[1])), indent=1))
