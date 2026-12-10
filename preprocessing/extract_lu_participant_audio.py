
from pathlib import Path
import re

import numpy as np
import pandas as pd
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "English_Lu" / "audio"
)

RAW_DIR = PROJECT_ROOT / "dataset" / "raw" / "English_Lu"

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "lu_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "English_Lu" / "participant_audio"
)

SILENCE_SECONDS = 0.25


def extract_participant_intervals(cha_file):

    with open(cha_file, "r", encoding="utf-8-sig") as file:
        lines = file.readlines()

    intervals = []
    current_speaker = None
    current_turn = []

    def save_turn(speaker, turn_lines):

        if speaker != "PAR":
            return

        turn_text = " ".join(turn_lines)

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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)

    chat_files = {
        path.stem: path
        for path in RAW_DIR.rglob("*.cha")
    }

    print("Manifest participants:", len(manifest))
    print("CHAT files found:", len(chat_files))

    successful = 0
    errors = []

    for index, row in manifest.iterrows():

        participant_id = str(row["participant_id"])

        audio_file = AUDIO_DIR / f"{participant_id}.wav"
        chat_file = chat_files.get(participant_id)

        output_file = OUTPUT_DIR / f"{participant_id}.wav"

        print(
            f"Processing {index + 1}/{len(manifest)}:",
            participant_id
        )

        try:

            if not audio_file.exists():
                raise FileNotFoundError(
                    f"Audio missing: {audio_file}"
                )

            if chat_file is None:
                raise FileNotFoundError(
                    f"CHAT file missing for {participant_id}"
                )

            intervals = extract_participant_intervals(chat_file)

            if not intervals:
                raise ValueError(
                    "No participant speech intervals found"
                )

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
                raise ValueError(
                    "No valid audio segments after timestamp checking"
                )

            silence = np.zeros(
                int(sample_rate * SILENCE_SECONDS),
                dtype=audio.dtype
            )

            combined = []

            for segment_index, segment in enumerate(segments):

                combined.append(segment)

                if segment_index < len(segments) - 1:
                    combined.append(silence)

            participant_audio = np.concatenate(combined)

            sf.write(
                output_file,
                participant_audio,
                sample_rate,
                subtype="PCM_16"
            )

            successful += 1

        except Exception as error:

            errors.append(
                f"{participant_id}: {error}"
            )

    print("\nENGLISH LU AUDIO EXTRACTION SUMMARY")
    print("Successfully processed:", successful)
    print("Errors:", len(errors))
    print("Output directory:", OUTPUT_DIR)

    for error in errors:
        print(error)


if __name__ == "__main__":
    main()
