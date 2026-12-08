
from pathlib import Path
import subprocess

# Project root
ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "dataset" / "raw" / "English_Lu"
OUTPUT = ROOT / "dataset" / "processed" / "English_Lu" / "audio"

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000

processed = 0
errors = []

print("=" * 55)
print("ENGLISH LU AUDIO PREPROCESSING")
print("=" * 55)

# Find all MP3 files recursively
audio_files = sorted(DATA.rglob("*.mp3"))

print("MP3 files found:", len(audio_files))

for file in audio_files:

    try:
        # Preserve the original filename
        output_file = OUTPUT / f"{file.stem}.wav"

        command = [
            "ffmpeg",
            "-y",
            "-i", str(file),
            "-ac", "1",
            "-ar", str(TARGET_SR),
            "-c:a", "pcm_s16le",
            str(output_file)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr[-1000:])

        processed += 1

    except Exception as e:
        errors.append(f"{file.name}: {e}")

print("\nPREPROCESSING SUMMARY")
print("Successfully processed:", processed)
print("Errors:", len(errors))

if errors:
    for error in errors:
        print(error)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT)

print("\nPREPROCESSING COMPLETED")
