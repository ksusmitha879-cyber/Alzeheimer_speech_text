
import whisper
from pathlib import Path
from tqdm import tqdm

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "participant_audio"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "asr_transcripts"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("ADReSS WHISPER ASR TRANSCRIPTION")
print("=" * 55)

# Load Whisper base model
print("\nLoading Whisper base model...")
model = whisper.load_model("base", device="cpu")

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

successful = 0
errors = []

for audio_file in tqdm(audio_files, desc="Transcribing"):

    output_file = OUTPUT_DIR / (audio_file.stem + ".txt")

    try:
        # Skip files already transcribed
        # Regenerate transcripts from participant-only audio
        if output_file.exists():
            output_file.unlink()

        result = model.transcribe(
            str(audio_file),
            language="en",
            task="transcribe",
            fp16=False
        )

        transcript = result["text"].strip()

        output_file.write_text(
            transcript,
            encoding="utf-8"
        )

        successful += 1

    except Exception as error:
        errors.append((audio_file.name, str(error)))

print("\n" + "=" * 55)
print("ASR TRANSCRIPTION SUMMARY")
print("=" * 55)

print("Total audio files:", len(audio_files))
print("Successfully processed:", successful)
print("Errors:", len(errors))

if errors:
    print("\nERROR DETAILS:")
    for filename, message in errors:
        print(filename, ":", message)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nASR TRANSCRIPTION COMPLETED")
