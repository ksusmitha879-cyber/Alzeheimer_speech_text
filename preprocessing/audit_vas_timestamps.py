
from pathlib import Path
import re
import zipfile
import pandas as pd

root = Path(__file__).resolve().parents[1]
zip_path = root / "dataset/raw/VAS/transcript/transcripts.zip"

rows = []

with zipfile.ZipFile(zip_path, "r") as archive:

    files = [
        name for name in archive.namelist()
        if re.search(r"\d+\.cha$", name)
    ]

    for name in files:

        lines = archive.read(name).decode(
            "utf-8", errors="replace"
        ).splitlines()

        intervals = []

        for line in lines:
            if not line.startswith("*PAR:"):
                continue

            matches = re.findall(r"(\d+)_(\d+)", line)

            if matches:
                start, end = map(int, matches[-1])

                if end > start:
                    intervals.append((start, end))

        out_of_order = 0
        overlaps = 0
        short_intervals = 0

        for i, (start, end) in enumerate(intervals):

            if end - start < 250:
                short_intervals += 1

            if i > 0:
                previous_start, previous_end = intervals[i - 1]

                if start < previous_start:
                    out_of_order += 1

                if start < previous_end:
                    overlaps += 1

        rows.append({
            "participant": name,
            "valid_intervals": len(intervals),
            "out_of_order": out_of_order,
            "overlaps": overlaps,
            "under_250ms": short_intervals
        })

df = pd.DataFrame(rows)

print("Participants:", len(df))
print("\nTotal interval quality results:")
print(
    df[
        ["valid_intervals", "out_of_order",
         "overlaps", "under_250ms"]
    ].sum().to_string()
)

print("\nParticipants with out-of-order intervals:",
      (df["out_of_order"] > 0).sum())

print("Participants with overlapping intervals:",
      (df["overlaps"] > 0).sum())

print("\nParticipants with most interval issues:")
print(
    df.sort_values(
        ["out_of_order", "overlaps"],
        ascending=False
    ).head(15).to_string(index=False)
)
