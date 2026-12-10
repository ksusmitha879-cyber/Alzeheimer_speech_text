import whisper
from pathlib import Path
import pandas as pd

AUDIO_DIR = Path(
    "dataset/processed/ADReSS/participant_audio_normalized"
)

OUTPUT_DIR = Path(
    "dataset/processed/ADReSS/asr_small_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Whisper Small model...")

model = whisper.load_model("small", device="cpu")

results = []

audio_files = sorted(AUDIO_DIR.glob("*.wav"))

print("Audio files found:", len(audio_files))

for audio_file in audio_files:

    print("\nTranscribing:", audio_file.stem)

    result = model.transcribe(
        str(audio_file),
        language="en",
        task="transcribe",
        fp16=False,
        temperature=0,
        condition_on_previous_text=False
    )

    transcript = result["text"].strip()

    output_file = OUTPUT_DIR / f"{audio_file.stem}.txt"

    output_file.write_text(
        transcript,
        encoding="utf-8"
    )

    segments = result.get("segments", [])

    avg_logprob = (
        sum(s["avg_logprob"] for s in segments) / len(segments)
        if segments else None
    )

    avg_no_speech = (
        sum(s["no_speech_prob"] for s in segments) / len(segments)
        if segments else None
    )

    results.append({
        "participant_id": audio_file.stem,
        "word_count": len(transcript.split()),
        "avg_logprob": avg_logprob,
        "avg_no_speech_prob": avg_no_speech
    })

    print("Transcript:", transcript)

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "quality_summary.csv",
    index=False
)

print("\nWHISPER SMALL TEST COMPLETED")
print("Output directory:", OUTPUT_DIR)