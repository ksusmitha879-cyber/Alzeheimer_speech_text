

from pathlib import Path
import re
import soundfile as sf
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AUDIO_DIR = PROJECT_ROOT / "dataset/processed/ADReSS/audio"
RAW_DIR = PROJECT_ROOT / "dataset/raw/ADReSS"
OUTPUT_DIR = PROJECT_ROOT / "dataset/processed/ADReSS/participant_audio"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# First test only S001. We will process all participants after validation.
TEST_ONLY = None


def extract_participant_intervals(cha_file):
    with open(cha_file, "r", encoding="utf-8-sig") as f:
        lines = f.readlines()

    intervals = []
    current_speaker = None
    current_turn = []

    def save_turn(speaker, turn_lines):
        if speaker != "PAR":
            return

        turn_text = " ".join(turn_lines)

        # Find the timestamp at the end of the complete speaker turn.
        matches = re.findall(r"(\d+)_(\d+)", turn_text)

        if matches:
            start_ms, end_ms = map(int, matches[-1])

            if end_ms > start_ms:
                intervals.append((start_ms, end_ms))

    for line in lines:
        if re.match(r"^\*[A-Z]+:", line):
            save_turn(current_speaker, current_turn)

            speaker_match = re.match(r"^\*([A-Z]+):", line)
            current_speaker = speaker_match.group(1)
            current_turn = [line]

        elif current_speaker is not None:
            current_turn.append(line)

    save_turn(current_speaker, current_turn)

    return intervals


def main():
    cha_files = sorted(RAW_DIR.rglob("*.cha"))

    print("CHAT files found:", len(cha_files))

    successful = 0
    errors = []

    for cha_file in cha_files:
        participant_id = cha_file.stem

        if TEST_ONLY is not None and participant_id != TEST_ONLY:
            continue

        try:
            audio_file = AUDIO_DIR / f"{participant_id}.wav"

            if not audio_file.exists():
                errors.append(f"{participant_id}: Audio file missing")
                continue

            intervals = extract_participant_intervals(cha_file)

            if not intervals:
                errors.append(f"{participant_id}: No participant intervals")
                continue

            audio, sample_rate = sf.read(audio_file)

            if audio.ndim == 2:
                audio = audio.mean(axis=1)

            segments = []

            for start_ms, end_ms in intervals:
                start = int(start_ms * sample_rate / 1000)
                end = int(end_ms * sample_rate / 1000)

                start = max(0, start)
                end = min(len(audio), end)

                if end > start:
                    segments.append(audio[start:end])

            if not segments:
                errors.append(f"{participant_id}: No valid audio segments")
                continue

            silence = np.zeros(int(sample_rate * 0.25))
            combined = []

            for index, segment in enumerate(segments):
                combined.append(segment)

                if index < len(segments) - 1:
                    combined.append(silence)

            participant_audio = np.concatenate(combined)

            output_file = OUTPUT_DIR / f"{participant_id}.wav"
            sf.write(output_file, participant_audio, sample_rate)

            successful += 1
            print(f"Processed: {participant_id}")

        except Exception as e:
            errors.append(f"{participant_id}: {str(e)}")

    print("\nEXTRACTION SUMMARY")
    print("Successfully processed:", successful)
    print("Errors:", len(errors))

    for error in errors:
        print(error)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

