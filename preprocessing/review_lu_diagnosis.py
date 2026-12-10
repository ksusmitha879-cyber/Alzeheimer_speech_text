
from pathlib import Path
import re
import pandas as pd

ROOT = (
    Path(__file__).resolve().parents[1]
    / "dataset"
    / "raw"
    / "English_Lu"
)

rows = []

for folder in ["control", "Dementia"]:
    for file in sorted((ROOT / folder).rglob("*.cha")):
        text = file.read_text(
            encoding="utf-8",
            errors="replace"
        )

        participant_lines = re.findall(
            r"^@ID:.*\|PAR\|.*$",
            text,
            flags=re.MULTILINE
        )

        if not participant_lines:
            continue

        fields = participant_lines[0].split("|")
        diagnosis = fields[5].strip() if len(fields) > 5 else "UNKNOWN"

        if diagnosis not in ["Control", "Alzheimer's"]:
            rows.append({
                "folder": folder,
                "filename": file.stem,
                "diagnosis": diagnosis,
                "header": participant_lines[0]
            })

df = pd.DataFrame(rows)

print("Non-standard diagnosis records:", len(df))
print("\nDiagnosis counts:")
print(df["diagnosis"].value_counts())

print("\nParticipant details:")
print(
    df[["folder", "filename", "diagnosis"]]
    .to_string(index=False)
)
