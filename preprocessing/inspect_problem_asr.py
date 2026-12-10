from pathlib import Path
import soundfile as sf
import numpy as np

BASE = Path("dataset/processed/ADReSS")

PROBLEM_IDS = [
    "S002", "S007", "S015", "S080", "S107",
    "S139", "S170", "S182", "S189"
]

for pid in PROBLEM_IDS:
    audio_path = BASE / "participant_audio" / f"{pid}.wav"
    asr_path = BASE / "asr_transcripts" / f"{pid}.txt"
    ref_path = BASE / "reference_transcripts" / f"{pid}.txt"

    print("\n" + "=" * 60)
    print("PARTICIPANT:", pid)

    if audio_path.exists():
        audio, sr = sf.read(audio_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        duration = len(audio) / sr
        rms = np.sqrt(np.mean(audio ** 2))
        peak = np.max(np.abs(audio))

        print("Audio duration:", round(duration, 2), "seconds")
        print("Sample rate:", sr)
        print("RMS energy:", round(float(rms), 5))
        print("Peak amplitude:", round(float(peak), 5))
    else:
        print("AUDIO FILE MISSING")

    if ref_path.exists():
        print("\nREFERENCE TRANSCRIPT:")
        print(ref_path.read_text(encoding="utf-8")[:700])

    if asr_path.exists():
        print("\nWHISPER ASR TRANSCRIPT:")
        print(asr_path.read_text(encoding="utf-8")[:700])

print("\nINSPECTION COMPLETED")