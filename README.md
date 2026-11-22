# Pneuma

Pneuma renders a chest CT scan as an interactive 3D lung in the browser, overlays the lung nodules a trained 3D detection model flags, and shows which parts of the scan drove each detection.

> **Educational and ML-transparency tool. Not a medical device.** Pneuma does not diagnose, screen, or advise on any patient, and does not estimate cancer risk. It shows how a deep learning model processes the same public chest CT images radiologists learn from.

## Status

Early setup (November 2026). Nothing runs yet beyond a clickable UI mockup with invented data.

## Repository layout

| Path | Contents |
| --- | --- |
| `docs/` | Design decisions (`DECISIONS.md`) |
| `mockup/` | Throwaway UI mockup; open `mockup/index.html` in a browser |

Code is organised in one folder per component (data pipeline, model, inference service, web frontend). Each folder is added when its first code is written.

## Data

Pneuma uses the public [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) chest CT collection from The Cancer Imaging Archive, evaluated with the LUNA16 protocol. Scans are downloaded separately under TCIA's data-use terms and are never committed to this repository.

See `PROJECT_BRIEF.md` for scope, goals and timeline.
