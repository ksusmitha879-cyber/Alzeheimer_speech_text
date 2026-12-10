
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "dataset" / "raw" / "ADReSS"
OUTPUT = ROOT / "dataset" / "manifests"

OUTPUT.mkdir(parents=True, exist_ok=True)

records = []
errors = []

# Training participants and their verified folder labels
for group, label in [("cc", "HC"), ("cd", "AD")]:
    audio_dir = DATA / "train" / "audio" / "Full_wave_enhanced_audio" / group
    text_dir = DATA / "train" / "transcripts" / "transcription" / group

    audio_files = {p.stem: p for p in audio_dir.glob("*.wav")}
    text_files = {p.stem: p for p in text_dir.glob("*.cha")}

    missing_text = set(audio_files) - set(text_files)
    missing_audio = set(text_files) - set(audio_files)

    if missing_text or missing_audio:
        errors.append(
            f"{group}: missing transcripts={sorted(missing_text)}, "
            f"missing audio={sorted(missing_audio)}"
        )

    for participant_id in sorted(set(audio_files) & set(text_files)):
        records.append({
            "participant_id": participant_id,
            "dataset": "ADReSS",
            "split": "train",
            "label": label,
            "audio_path": str(audio_files[participant_id]),
            "transcript_path": str(text_files[participant_id])
        })

# Test participants: do not assign diagnosis labels
audio_dir = DATA / "test" / "audio" / "Full_wave_enhanced_audio"
text_dir = DATA / "test" / "transcripts" / "transcription"

audio_files = {p.stem: p for p in audio_dir.glob("*.wav")}
text_files = {p.stem: p for p in text_dir.glob("*.cha")}

missing_text = set(audio_files) - set(text_files)
missing_audio = set(text_files) - set(audio_files)

if missing_text or missing_audio:
    errors.append(
        f"test: missing transcripts={sorted(missing_text)}, "
        f"missing audio={sorted(missing_audio)}"
    )

for participant_id in sorted(set(audio_files) & set(text_files)):
    records.append({
        "participant_id": participant_id,
        "dataset": "ADReSS",
        "split": "test",
        "label": "",
        "audio_path": str(audio_files[participant_id]),
        "transcript_path": str(text_files[participant_id])
    })

df = pd.DataFrame(records)

# Save initial manifest
manifest_path = OUTPUT / "adress_manifest.csv"
df.to_csv(manifest_path, index=False)

print("\nPARTICIPANT COUNTS")
print(df.groupby(["split", "label"]).size())

print("\nTOTAL MATCHED PARTICIPANTS:", len(df))
print("TRAINING:", len(df[df["split"] == "train"]))
print("TEST:", len(df[df["split"] == "test"]))

print("\nMATCHING ERRORS:")
if errors:
    for error in errors:
        print(error)
else:
    print("No audio-transcript matching errors found.")

print("\nMANIFEST SAVED:", manifest_path)
