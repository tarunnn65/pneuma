"""Have nnDetection itself check our task folder (step E2). Runs in nnDetection's Python 3.8 on the pod:

    python /workspace/pneuma/training/check_task.py Task100_Pneuma

These are nnDetection's own checks (nndet/utils/check.py), the ones its preprocessing runs first:
  - check_dataset_file: dataset.json has the keys and types nnDetection expects;
  - check_data_and_label_splitted(full_check=True): every image and label exists and loads with
    nnDetection's own reader, image and label geometry match, and each JSON's instance IDs start at 1, are
    consecutive and match the label map.
They read the task from $det_data, which the pod sets to /workspace/nndet/data.
"""

import sys

from nndet.utils.check import check_data_and_label_splitted, check_dataset_file

if __name__ == "__main__":
    task = sys.argv[1]
    check_dataset_file(task)
    check_data_and_label_splitted(task, test=False, labels=True, full_check=True)
    print(f"nnDetection's checks of {task}: PASSED")
