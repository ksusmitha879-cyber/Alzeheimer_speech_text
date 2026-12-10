
import whisper
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "participant_audio_normalized_full"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "asr_normalized_full"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("FULL DATASET NORMALIZED AUDIO - WHISPER BASE")
print("=" * 55)

print("\nLoading Whisper Base model...")
model = whisper.load_model("base", device="cpu")

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

successful = 0
errors = []

print("Total audio files:", len(audio_files))

for audio_file in tqdm(audio_files, desc="Transcribing"):

    output_file = OUTPUT_DIR / f"{audio_file.stem}.txt"

    try:
        result = model.transcribe(
            str(audio_file),
            language="en",
            task="transcribe",
            fp16=False
        )

        output_file.write_text(
            result["text"].strip(),
            encoding="utf-8"
        )

        successful += 1

    except Exception as error:
        errors.append((audio_file.name, str(error)))

print("\n" + "=" * 55)
print("NORMALIZED ASR SUMMARY")
print("=" * 55)

print("Total audio files:", len(audio_files))
print("Successfully processed:", successful)
print("Errors:", len(errors))

if errors:
    for filename, message in errors:
        print(filename, ":", message)

print("\nOutput directory:", OUTPUT_DIR)
print("\nNORMALIZED ASR COMPLETED")
