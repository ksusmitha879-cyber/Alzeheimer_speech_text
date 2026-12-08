
from pathlib import Path
import csv
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "dataset" / "raw" / "English_Lu"
AUDIO = ROOT / "dataset" / "processed" / "English_Lu" / "audio"
TRANSCRIPTS = ROOT / "dataset" / "processed" / "English_Lu" / "transcript"
MANIFEST_DIR = ROOT / "dataset" / "manifests"

MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_FILE = MANIFEST_DIR / "lu_manifest.csv"
EXCLUDED_FILE = MANIFEST_DIR / "lu_excluded_participants.csv"

# Only exact, confirmed binary diagnoses are included.
LABEL_MAP = {
    "Control": "HC",
    "Alzheimer's": "AD"
}

records = []
excluded = []
errors = []

diagnosis_counts = Counter()
included_counts = Counter()

chat_files = sorted(DATA.rglob("*.cha"))

print("=" * 55)
print("ENGLISH LU MANIFEST CREATION")
print("=" * 55)
print("CHAT files found:", len(chat_files))


def get_participant_diagnosis(chat_file):
    """Read the diagnosis from the participant's @ID header."""

    with open(
        chat_file, "r", encoding="utf-8", errors="replace"
    ) as file:

        for line in file:
            if line.startswith("@ID:"):
                fields = line.split("|")

                if len(fields) >= 6 and fields[2].strip() == "PAR":
                    return fields[5].strip()

    return None


for chat_file in chat_files:

    participant_id = chat_file.stem

    try:
        diagnosis = get_participant_diagnosis(chat_file)

        if not diagnosis:
            errors.append(
                f"{participant_id}: participant diagnosis not found"
            )
            continue

        diagnosis_counts[diagnosis] += 1

        if diagnosis not in LABEL_MAP:
            excluded.append({
                "participant_id": participant_id,
                "source_diagnosis": diagnosis,
                "reason": "Not an exact confirmed binary diagnosis"
            })
            continue

        audio_path = AUDIO / f"{participant_id}.wav"
        transcript_path = TRANSCRIPTS / f"{participant_id}.txt"

        if not audio_path.exists():
            errors.append(f"{participant_id}: audio file missing")
            continue

        if not transcript_path.exists():
            errors.append(f"{participant_id}: transcript file missing")
            continue

        if transcript_path.stat().st_size == 0:
            errors.append(f"{participant_id}: transcript is empty")
            continue

        records.append({
            "participant_id": participant_id,
            "dataset": "English_Lu",
            "split": "external",
            "label": LABEL_MAP[diagnosis],
            "audio_path": str(audio_path.resolve()),
            "transcript_path": str(transcript_path.resolve())
        })

        included_counts[LABEL_MAP[diagnosis]] += 1

    except Exception as e:
        errors.append(f"{participant_id}: {e}")


# Save the confirmed binary manifest.
manifest_columns = [
    "participant_id",
    "dataset",
    "split",
    "label",
    "audio_path",
    "transcript_path"
]

with open(
    MANIFEST_FILE, "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(file, fieldnames=manifest_columns)
    writer.writeheader()
    writer.writerows(records)


# Save excluded diagnoses for transparent reporting.
excluded_columns = [
    "participant_id",
    "source_diagnosis",
    "reason"
]

with open(
    EXCLUDED_FILE, "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(file, fieldnames=excluded_columns)
    writer.writeheader()
    writer.writerows(excluded)


print("\nORIGINAL DIAGNOSIS COUNTS")
for diagnosis, count in sorted(diagnosis_counts.items()):
    print(f"{diagnosis}: {count}")

print("\nINCLUDED BINARY PARTICIPANTS")
print("HC:", included_counts["HC"])
print("AD:", included_counts["AD"])
print("Total included:", len(records))

print("\nEXCLUDED PARTICIPANTS:", len(excluded))
print("Errors:", len(errors))

if errors:
    print("\nERROR DETAILS")
    for error in errors:
        print(error)

print("\nMANIFEST:")
print(MANIFEST_FILE)

print("\nEXCLUSION AUDIT:")
print(EXCLUDED_FILE)

print("\nMANIFEST CREATION COMPLETED")
