

import re
import pandas as pd
from pathlib import Path
from jiwer import wer

BASE_DIR = Path("dataset/processed/ADReSS")

REFERENCE_DIR = BASE_DIR / "reference_transcripts"
ASR_BASE_DIR = BASE_DIR / "asr_transcripts"
ASR_NORMALIZED_DIR = BASE_DIR / "asr_normalized_full"


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


results = []
missing = []

reference_files = sorted(REFERENCE_DIR.glob("*.txt"))

print("=" * 65)
print("FULL DATASET WHISPER BASE WER COMPARISON")
print("=" * 65)
print("Reference transcripts found:", len(reference_files))

for reference_file in reference_files:

    participant_id = reference_file.stem

    original_file = ASR_BASE_DIR / reference_file.name
    normalized_file = ASR_NORMALIZED_DIR / reference_file.name

    if not original_file.exists() or not normalized_file.exists():
        missing.append(participant_id)
        continue

    reference = clean_text(
        reference_file.read_text(encoding="utf-8")
    )

    original = clean_text(
        original_file.read_text(encoding="utf-8")
    )

    normalized = clean_text(
        normalized_file.read_text(encoding="utf-8")
    )

    if not reference:
        print("Empty reference:", participant_id)
        continue

    original_wer = wer(reference, original)
    normalized_wer = wer(reference, normalized)

    results.append({
        "participant_id": participant_id,
        "base_original_wer": round(original_wer, 4),
        "base_normalized_wer": round(normalized_wer, 4),
        "wer_difference": round(
            normalized_wer - original_wer, 4
        )
    })


df = pd.DataFrame(results)

print("\nCOMPARISON RESULTS")
print("=" * 65)
print("Participants evaluated:", len(df))

if not df.empty:

    print("\nAVERAGE WER")
    print("=" * 65)

    print(
        df[[
            "base_original_wer",
            "base_normalized_wer"
        ]].mean().round(4)
    )

    improved = (df["wer_difference"] < 0).sum()
    worsened = (df["wer_difference"] > 0).sum()
    unchanged = (df["wer_difference"] == 0).sum()

    print("\nPARTICIPANT-LEVEL COMPARISON")
    print("=" * 65)
    print("Improved after normalization:", improved)
    print("Worsened after normalization:", worsened)
    print("Unchanged:", unchanged)

    print("\nMEAN WER CHANGE:")
    print(round(df["wer_difference"].mean(), 4))

    output_file = BASE_DIR / "asr_wer_full_comparison.csv"
    df.to_csv(output_file, index=False)

    print("\nSaved:", output_file)

else:
    print("No participants could be evaluated.")

print("\nMissing transcript pairs:", len(missing))

if missing:
    print("Missing participant IDs:", missing)

print("\nFULL DATASET WER COMPARISON COMPLETED")

