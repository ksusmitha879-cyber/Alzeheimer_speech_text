
from pathlib import Path
import soundfile as sf
from scipy.signal import resample_poly
import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "dataset" / "raw" / "ADReSS"
OUTPUT = ROOT / "dataset" / "processed" / "ADReSS" / "audio"

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000

audio_folders = [
    DATA / "train" / "audio" / "Full_wave_enhanced_audio" / "cc",
    DATA / "train" / "audio" / "Full_wave_enhanced_audio" / "cd",
    DATA / "test" / "audio" / "Full_wave_enhanced_audio"
]

processed = 0
errors = []

print("=" * 55)
print("ADReSS AUDIO PREPROCESSING")
print("=" * 55)

for folder in audio_folders:

    if not folder.exists():
        errors.append(f"Folder not found: {folder}")
        continue

    for file in sorted(folder.glob("*.wav")):

        try:
            audio, sample_rate = sf.read(
                str(file),
                dtype="float32",
                always_2d=True
            )

            # Convert to mono if necessary
            if audio.shape[1] > 1:
                audio = np.mean(audio, axis=1)
            else:
                audio = audio[:, 0]

            # Resample to 16 kHz
            if sample_rate != TARGET_SR:
                audio = resample_poly(
                    audio, 160, 441
                )

            output_file = OUTPUT / file.name

            sf.write(
                str(output_file),
                audio,
                TARGET_SR,
                subtype="PCM_16"
            )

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
