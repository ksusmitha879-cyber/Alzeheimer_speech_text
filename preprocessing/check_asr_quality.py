
import pandas as pd
from pathlib import Path

FEATURE_DIR = Path("dataset/processed/ADReSS/features")
TRANSCRIPT_DIR = Path("dataset/processed/ADReSS/asr_transcripts")
AUDIO_DIR = Path("dataset/processed/ADReSS/participant_audio")

asr = pd.read_csv(FEATURE_DIR / "asr_linguistic_features.csv")
reference = pd.read_csv(
    FEATURE_DIR / "reference_linguistic_features.csv"
)

comparison = asr[
    ["participant_id", "word_count", "split", "label"]
].merge(
    reference[["participant_id", "word_count"]],
    on="participant_id",
    suffixes=("_asr", "_reference")
)

print("\nASR QUALITY SUMMARY")
print("Total participants:", len(comparison))
print("ASR transcripts with fewer than 20 words:")
problematic = comparison[comparison["word_count_asr"] < 20]

print(problematic.to_string(index=False))

print("\nEMPTY TRANSCRIPTS:")

empty = []

for file in TRANSCRIPT_DIR.glob("*.txt"):
    if not file.read_text(encoding="utf-8").strip():
        empty.append(file.stem)

print(empty if empty else "No empty transcripts")

print("\nSHORT AUDIO RECORDINGS:")

for participant_id in problematic["participant_id"]:
    audio_file = AUDIO_DIR / f"{participant_id}.wav"

    if audio_file.exists():
        import soundfile as sf
        audio, sr = sf.read(audio_file)
        duration = len(audio) / sr
        print(participant_id, ":", round(duration, 2), "seconds")

print("\nASR QUALITY CHECK COMPLETED")
