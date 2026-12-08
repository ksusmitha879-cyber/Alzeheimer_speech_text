
import io
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = (
    PROJECT_ROOT / "dataset" / "raw" / "VAS" /
    "transcript" / "transcripts.zip"
)

AUDIO_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "VAS" / "audio"
)

TRANSCRIPT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "VAS" / "transcripts"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "vas_manifest.csv"
)

COLUMNS = [
    "participant_id",
    "dataset",
    "split",
    "label",
    "audio_path",
    "transcript_path",
]


# Protect existing manifest data
if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:
    raise RuntimeError(
        "VAS manifest is not empty. Stopping to avoid overwriting data."
    )


# Read metadata spreadsheet directly from ZIP
with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    excel_file = next(
        name for name in archive.namelist()
        if Path(name).name.lower() == "0demo.xlsx"
    )

    metadata = pd.read_excel(
        io.BytesIO(archive.read(excel_file))
    )


rows = []
missing_files = []
invalid_labels = []

for _, record in metadata.iterrows():

    raw_id = record["VAS ID"]
    label = record["H/MCI/D"]

    if pd.isna(raw_id):
        continue

    participant_number = int(raw_id)
    file_id = f"{participant_number:03d}"

    audio_path = AUDIO_DIR / f"{file_id}.wav"
    transcript_path = TRANSCRIPT_DIR / f"{file_id}.txt"

    # Keep only participants with both processed files
    if not audio_path.exists() or not transcript_path.exists():
        missing_files.append(file_id)
        continue

    if pd.isna(label) or str(label).strip() not in ["H", "MCI", "D"]:
        invalid_labels.append(file_id)
        continue

    rows.append({
        "participant_id": f"VAS{file_id}",
        "dataset": "VAS",
        "split": "external",
        "label": str(label).strip(),
        "audio_path": str(audio_path.resolve()),
        "transcript_path": str(transcript_path.resolve()),
    })


manifest = pd.DataFrame(rows, columns=COLUMNS)

if manifest["participant_id"].duplicated().any():
    raise RuntimeError("Duplicate participant IDs detected.")

if manifest.empty:
    raise RuntimeError("No valid participants found. Manifest not written.")

manifest.to_csv(OUTPUT_PATH, index=False)

print("VAS manifest created successfully.")
print("Participants:", len(manifest))
print("\nDiagnosis counts:")
print(manifest["label"].value_counts().sort_index())

print("\nMissing audio/transcript pairs:", len(missing_files))
print("Invalid or missing labels:", len(invalid_labels))
print("Output:", OUTPUT_PATH)

print("\nManifest sample:")
print(manifest.head().to_string(index=False))
