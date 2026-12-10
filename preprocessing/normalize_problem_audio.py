
import soundfile as sf
import numpy as np
from pathlib import Path

AUDIO_DIR = Path("dataset/processed/ADReSS/participant_audio")

OUTPUT_DIR = Path(
    "dataset/processed/ADReSS/participant_audio_normalized_full"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RMS = 0.05
MAX_PEAK = 0.89
MAX_GAIN = 100

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

print("=" * 60)
print("FULL DATASET AUDIO NORMALISATION")
print("=" * 60)

print("Total recordings:", len(audio_files))

processed = 0
skipped = 0

for index, input_file in enumerate(audio_files, start=1):

    output_file = OUTPUT_DIR / input_file.name

    audio, sr = sf.read(input_file)

    original_rms = np.sqrt(np.mean(audio ** 2))
    original_peak = np.max(np.abs(audio))

    if original_rms == 0 or original_peak == 0:
        print(input_file.stem, "- Silent audio. Skipped.")
        skipped += 1
        continue

    gain = min(
        TARGET_RMS / original_rms,
        MAX_PEAK / original_peak,
        MAX_GAIN
    )

    normalized_audio = audio * gain

    sf.write(
        output_file,
        normalized_audio,
        sr,
        subtype="PCM_16"
    )

    processed += 1

    if index % 10 == 0 or index == len(audio_files):
        print(f"Processed {index}/{len(audio_files)}")

print("\nNORMALISATION COMPLETED")
print("Successfully processed:", processed)
print("Skipped:", skipped)
print("Output folder:", OUTPUT_DIR)
