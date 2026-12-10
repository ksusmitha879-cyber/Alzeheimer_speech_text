
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "raw" / "ADReSS"

print("=" * 60)
print("ADReSS AUDIO AND TRANSCRIPT INSPECTION")
print("=" * 60)

# Inspect audio files
audio_dirs = [
    DATA / "train/audio/Full_wave_enhanced_audio/cc",
    DATA / "train/audio/Full_wave_enhanced_audio/cd",
    DATA / "test/audio/Full_wave_enhanced_audio"
]

print("\nAUDIO INFORMATION")

for folder in audio_dirs:
    if not folder.exists():
        print(f"\nFolder not found: {folder}")
        continue

    files = sorted(folder.glob("*.wav"))

    print(f"\nFolder: {folder.relative_to(DATA)}")
    print("Number of WAV files:", len(files))

    for file in files[:2]:
        info = sf.info(str(file))

        print(f"\nFile: {file.name}")
        print("Sample rate:", info.samplerate)
        print("Channels:", info.channels)
        print("Duration:", round(info.duration, 2), "seconds")
        print("Audio format:", info.format)
        print("Subtype:", info.subtype)

# Inspect transcripts
transcript_dirs = [
    DATA / "train/transcripts/transcription/cc",
    DATA / "train/transcripts/transcription/cd",
    DATA / "test/transcripts/transcription"
]

print("\n" + "=" * 60)
print("TRANSCRIPT INFORMATION")
print("=" * 60)

for folder in transcript_dirs:
    if not folder.exists():
        print(f"\nFolder not found: {folder}")
        continue

    files = sorted(folder.glob("*.cha"))

    print(f"\nFolder: {folder.relative_to(DATA)}")
    print("Number of CHA files:", len(files))

    if files:
        file = files[0]

        print("\nSample transcript:", file.name)

        with open(file, "r", encoding="utf-8", errors="replace") as f:
            content = f.readlines()

        for line in content[:20]:
            print(line.rstrip())

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)
