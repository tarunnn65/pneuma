# Pneuma

Pneuma renders a chest CT scan as an interactive 3D lung in the browser, overlays the lung nodules a trained 3D detection model flags, and shows which parts of the scan drove each detection.

> **Educational and ML-transparency tool. Not a medical device.** Pneuma does not diagnose, screen, or advise on any patient, and does not estimate cancer risk. It shows how a deep learning model processes the same public chest CT images radiologists learn from.

## Planned system

| Component | Role | Technology |
| --- | --- | --- |
| Data pipeline | Load DICOM scans, convert to Hounsfield units, resample, parse radiologist annotations | Python, pydicom, NumPy |
| Detection model | 3D nodule detection on CT volumes | PyTorch, nnDetection |
| Evaluation | LUNA16 protocol: FROC sensitivity at 0.125 to 8 false positives per scan | Python |
| Inference service | Run detection and saliency on a scan | GPU API on Modal |
| GPU optimisation | One custom kernel for the measured inference bottleneck | Triton |
| Interpretability | Per-nodule 3D saliency volumes | Grad-CAM adapted to 3D |
| Frontend | Volume rendering, overlays, nodule panel | SvelteKit, Three.js, GLSL raymarching |

## Status

Work in progress (December 2026).

- **Data pipeline:** a DICOM loader that builds a Hounsfield-unit volume in (z, y, x) order with spacing in mm, lung and other CT windows, and an interactive slice viewer.
- **Warm-up (`sandbox/`):** a 2D U-Net built nnU-Net style, trained on synthetic shapes, with object-level evaluation (one-to-one Hungarian matching at IoU ≥ 0.1, sensitivity by object size) as a rehearsal for FROC, plus effective-receptive-field analysis. This is learning code, not part of the final model.
- **Next:** annotation parsing and nnDetection end to end on a small set of scans, then full training.

## Repository layout

| Path | Contents |
| --- | --- |
| `pipeline/` | DICOM loading, windowing and the slice viewer (`pneuma_pipeline`) |
| `sandbox/` | The 2D U-Net warm-up: data, model, training, evaluation and figures (`pneuma_sandbox`) |
| `mockup/` | Clickable UI mockup with invented data; open `mockup/index.html` in a browser |

## Running

Python 3.12, managed with [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
uv run pytest
uv run python -m pneuma_pipeline.view data/lidc_idri/LIDC-IDRI-0001/*/CT_*
uv run python -m pneuma_sandbox.train --epochs 30
```

## Data

Pneuma uses the public [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) chest CT collection from The Cancer Imaging Archive, evaluated with the LUNA16 protocol. Scans are downloaded separately under TCIA's data-use terms and are never committed to this repository.

## License

[MIT](LICENSE)
