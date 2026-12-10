
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "raw" / "English_Lu"

rows = []

for folder in ["control", "Dementia"]:
    for file in (ROOT / folder).rglob("*.cha"):
        text = file.read_text(encoding="utf-8", errors="replace")

        participant_lines = re.findall(
            r"^@ID:.*\|PAR\|.*$",
            text,
            flags=re.MULTILINE
        )

        diagnosis = None

        if participant_lines:
            fields = participant_lines[0].split("|")
            if len(fields) > 5:
                diagnosis = fields[5].strip()

        rows.append({
            "folder": folder,
            "filename": file.stem,
            "diagnosis": diagnosis,
            "participant_header": participant_lines[0]
                if participant_lines else "MISSING"
        })

df = pd.DataFrame(rows)

print("Total transcripts:", len(df))
print("\nDiagnosis counts:")
print(df.groupby(["folder", "diagnosis"]).size())

print("\nMissing participant headers:")
print(df[df["diagnosis"].isna() | (df["diagnosis"] == "MISSING")])

print("\nUnexpected diagnosis values:")
print(df[~df["diagnosis"].isin(["Control", "Alzheimer's"])])

print("\nSample records:")
print(df.head(10).to_string(index=False))
