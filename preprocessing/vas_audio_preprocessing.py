
import io
import tarfile
import subprocess
from pathlib import Path

import wave


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TAR_PATH = PROJECT_ROOT / "dataset" / "raw" / "VAS" / "audio" / "audio.tar"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "VAS" / "audio"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

success_count = 0
error_count = 0

with tarfile.open(TAR_PATH, "r") as tar:
    wav_members = [
        member for member in tar.getmembers()
        if member.isfile() and member.name.lower().endswith(".wav")
    ]

    print("WAV files found:", len(wav_members))

    for member in wav_members:
        try:
            audio_bytes = tar.extractfile(member).read()

            # Verify the source WAV before conversion
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                original_rate = wav.getframerate()
                original_channels = wav.getnchannels()

            filename = Path(member.name).name
            output_path = OUTPUT_DIR / filename

            # Convert to 16 kHz, mono, 16-bit PCM
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i", "pipe:0",
                    "-ar", "16000",
                    "-ac", "1",
                    "-c:a", "pcm_s16le",
                    str(output_path)
                ],
                input=audio_bytes,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True
            )

            success_count += 1

            print(
                f"Processed {filename} | "
                f"Original: {original_rate} Hz, "
                f"{original_channels} channels"
            )

        except Exception as error:
            error_count += 1
            print("ERROR:", member.name, "|", error)

print("\nPreprocessing completed.")
print("Successful:", success_count)
print("Errors:", error_count)
print("Output folder:", OUTPUT_DIR)
