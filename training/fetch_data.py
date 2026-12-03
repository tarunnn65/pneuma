"""Download the CT scans listed in a case file from IDC, and TCIA's LIDC XML annotations (step E2).

On a Runpod pod this rebuilds the same data/ folder I have locally, so the export runs there instead of
uploading 1-60 GB from my Mac. Run from the repo root:
    uv run --with idc-index python training/fetch_data.py training/cases_20.txt data

Each line of the case file is "<patient ID> <CT series UID>". Scans land in
data/lidc_idri/<patient>/<study UID>/CT_<series UID>, the layout the pipeline reads, and anything already
there is skipped. Only the CTs are fetched: the SEG and SR series are used by the tests, not the export.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

XML_ZIP = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"


def fetch_scans(case_file: Path, data: Path) -> None:
    from idc_index import IDCClient   # only this script needs it, so it isn't a pipeline dependency

    wanted = [line.split() for line in case_file.read_text().splitlines() if line.strip()]
    have = {p.name.removeprefix("CT_") for p in (data / "lidc_idri").glob("*/*/CT_*")}
    missing = [uid for _, uid in wanted if uid not in have]
    print(f"{len(wanted)} scans listed, {len(wanted) - len(missing)} already here, downloading {len(missing)}")
    if missing:
        IDCClient().download_from_selection(
            seriesInstanceUID=missing, downloadDir=str(data / "lidc_idri"),
            dirTemplate="%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID", quiet=True)
    for patient, uid in wanted:   # every listed scan must now be in place, under the patient it belongs to
        if not list((data / "lidc_idri" / patient).glob(f"*/CT_{uid}")):
            raise RuntimeError(f"{patient} {uid} is missing after the download")


def fetch_xml(data: Path) -> None:
    target = data / "lidc_xml"
    if any(target.rglob("*.xml")):
        print(f"XML already in {target}")
        return
    # A downloaded archive is untrusted, so it goes into its own empty folder, and every member is checked
    # to stay inside the target folder before anything is extracted.
    download = data / "downloads"
    download.mkdir(parents=True, exist_ok=True)
    archive = download / "LIDC-XML-only.zip"
    urllib.request.urlretrieve(XML_ZIP, archive)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (target / name).resolve().is_relative_to(target.resolve()):
                raise RuntimeError(f"zip member {name} would land outside {target}")
        z.extractall(target)
    print(f"{sum(1 for _ in target.rglob('*.xml'))} XML files in {target}")


if __name__ == "__main__":
    case_file, data = Path(sys.argv[1]), Path(sys.argv[2])
    fetch_scans(case_file, data)
    fetch_xml(data)
