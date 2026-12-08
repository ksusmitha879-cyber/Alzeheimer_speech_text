
from pathlib import Path
import re

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import parselmouth
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "dataset" / "raw" / "English_Lu"

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "lu_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "English_Lu" / "features"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "acoustic_features.csv"
ERROR_FILE = OUTPUT_DIR / "acoustic_feature_errors.csv"

TARGET_SAMPLE_RATE = 16000

TIMESTAMP_PATTERN = re.compile(r"(\d+)_(\d+)")


# ============================================================
# FIND RAW FILES
# ============================================================

def find_participant_files():

    audio_files = {}

    chat_files = {}

    for path in RAW_DIR.rglob("*"):

        if not path.is_file():
            continue

        participant_id = path.stem.upper()

        if path.suffix.lower() in [".mp3", ".wav", ".flac"]:
            if participant_id in audio_files:
                raise ValueError(
                    f"Duplicate audio file for {participant_id}"
                )
            audio_files[participant_id] = path

        elif path.suffix.lower() == ".cha":
            if participant_id in chat_files:
                raise ValueError(
                    f"Duplicate CHAT file for {participant_id}"
                )
            chat_files[participant_id] = path

    return audio_files, chat_files


# ============================================================
# EXTRACT PARTICIPANT CHAT INTERVALS
# ============================================================

def extract_participant_intervals(chat_path):

    intervals = []

    current_speaker = None

    current_text = []

    def save_current():

        if current_speaker != "PAR" or not current_text:
            return

        text = " ".join(current_text)

        matches = list(
            TIMESTAMP_PATTERN.finditer(text)
        )

        if not matches:
            return

        match = matches[-1]

        start_ms = int(match.group(1))
        end_ms = int(match.group(2))

        if end_ms <= start_ms:
            return

        utterance_text = text[:match.start()].strip()

        intervals.append({
            "start": start_ms / 1000.0,
            "end": end_ms / 1000.0,
            "text": utterance_text
        })

    with open(
        chat_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            if line.startswith("*"):

                save_current()

                current_text = []

                speaker_match = re.match(
                    r"\*([^:]+):\s*(.*)",
                    line
                )

                if speaker_match:

                    current_speaker = (
                        speaker_match.group(1).upper()
                    )

                    current_text.append(
                        speaker_match.group(2)
                    )

            elif line.startswith("%") or line.startswith("@"):

                continue

            elif current_speaker == "PAR":

                current_text.append(line)

        save_current()

    return intervals


# ============================================================
# SAFE STATISTICS
# ============================================================

def safe_mean(values):

    return (
        float(np.mean(values))
        if len(values) else 0.0
    )


def safe_std(values):

    return (
        float(np.std(values))
        if len(values) else 0.0
    )


# ============================================================
# ACOUSTIC FEATURE EXTRACTION
# ============================================================

def extract_features(audio_path, chat_path):

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample original audio to 16 kHz.
    if sample_rate != TARGET_SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=TARGET_SAMPLE_RATE
        )

        sample_rate = TARGET_SAMPLE_RATE

    intervals = extract_participant_intervals(
        chat_path
    )

    segments = []

    participant_text = []

    valid_intervals = []

    for interval in intervals:

        start_sample = int(
            interval["start"] * sample_rate
        )

        end_sample = int(
            interval["end"] * sample_rate
        )

        start_sample = max(0, start_sample)

        end_sample = min(
            len(audio),
            end_sample
        )

        if end_sample <= start_sample:
            continue

        segment = audio[start_sample:end_sample]

        if len(segment) < int(0.25 * sample_rate):
            continue

        segments.append(segment)

        participant_text.append(
            interval["text"]
        )

        valid_intervals.append(interval)

    if not segments:

        raise ValueError(
            "No valid participant audio intervals found."
        )

    # Gaps between participant turns.
    # These may include interviewer speech and are not
    # interpreted as pure within-turn hesitation.

    pauses = []

    for i in range(1, len(valid_intervals)):

        gap = (
            valid_intervals[i]["start"]
            - valid_intervals[i - 1]["end"]
        )

        if gap > 0:
            pauses.append(gap)

    pitch_values = []

    intensity_values = []

    zcr_values = []

    centroid_values = []

    rms_values = []

    rolloff_values = []

    speech_duration = 0.0

    for segment in segments:

        speech_duration += (
            len(segment) / sample_rate
        )

        sound = parselmouth.Sound(
            segment,
            sampling_frequency=sample_rate
        )

        # Pitch

        pitch = sound.to_pitch(
            time_step=0.01,
            pitch_floor=75,
            pitch_ceiling=500
        )

        pitch_array = (
            pitch.selected_array["frequency"]
        )

        pitch_array = pitch_array[
            pitch_array > 0
        ]

        if len(pitch_array):
            pitch_values.extend(
                pitch_array.tolist()
            )

        # Intensity

        intensity = sound.to_intensity(
            minimum_pitch=75,
            time_step=0.01
        )

        intensity_array = (
            intensity.values.flatten()
        )

        if len(intensity_array):
            intensity_values.extend(
                intensity_array.tolist()
            )

        # Zero-crossing rate

        zcr = librosa.feature.zero_crossing_rate(
            y=segment
        )

        zcr_values.extend(
            zcr.flatten().tolist()
        )

        # Spectral centroid

        centroid = librosa.feature.spectral_centroid(
            y=segment,
            sr=sample_rate
        )

        centroid_values.extend(
            centroid.flatten().tolist()
        )

        # RMS energy

        rms = librosa.feature.rms(
            y=segment
        )

        rms_values.extend(
            rms.flatten().tolist()
        )

        # Spectral rolloff

        rolloff = librosa.feature.spectral_rolloff(
            y=segment,
            sr=sample_rate
        )

        rolloff_values.extend(
            rolloff.flatten().tolist()
        )

    full_text = " ".join(participant_text)

    words = re.findall(
        r"\b[\w']+\b",
        full_text
    )

    return {

        "speech_duration_seconds": speech_duration,

        "number_of_utterances": len(segments),

        "word_count": len(words),

        "speaking_rate_words_per_second": (
            len(words) / speech_duration
            if speech_duration > 0 else 0
        ),

        "mean_pause_duration_seconds": safe_mean(pauses),

        "total_pause_duration_seconds": float(
            np.sum(pauses)
        ),

        "mean_pitch_hz": safe_mean(pitch_values),

        "std_pitch_hz": safe_std(pitch_values),

        "mean_intensity_db": safe_mean(intensity_values),

        "std_intensity_db": safe_std(intensity_values),

        "mean_zero_crossing_rate": safe_mean(zcr_values),

        "mean_spectral_centroid": safe_mean(centroid_values),

        "mean_rms_energy": safe_mean(rms_values),

        "mean_spectral_rolloff": safe_mean(rolloff_values)

    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print("ENGLISH LU ACOUSTIC FEATURE EXTRACTION")

    print("=" * 60)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    required_columns = [
        "participant_id",
        "dataset",
        "split",
        "label"
    ]

    for column in required_columns:

        if column not in manifest.columns:

            raise ValueError(
                f"Missing manifest column: {column}"
            )

    manifest = manifest[
        (manifest["dataset"] == "English_Lu")
        & (manifest["split"] == "external")
    ].copy()

    if manifest["participant_id"].duplicated().any():

        raise ValueError(
            "Duplicate participant IDs in manifest."
        )

    manifest["participant_id"] = (
        manifest["participant_id"]
        .astype(str)
        .str.upper()
    )

    manifest_lookup = (
        manifest.set_index("participant_id")
        .to_dict("index")
    )

    audio_files, chat_files = find_participant_files()

    print("Manifest participants:", len(manifest))

    print("Raw audio files:", len(audio_files))

    print("Raw CHAT files:", len(chat_files))

    results = []

    errors = []

    for participant_id in tqdm(
        sorted(manifest_lookup)
    ):

        try:

            if participant_id not in audio_files:

                raise FileNotFoundError(
                    "Matching raw audio not found."
                )

            if participant_id not in chat_files:

                raise FileNotFoundError(
                    "Matching raw CHAT transcript not found."
                )

            features = extract_features(
                audio_files[participant_id],
                chat_files[participant_id]
            )

            features["participant_id"] = participant_id

            metadata = manifest_lookup[participant_id]

            features["dataset"] = metadata["dataset"]

            features["split"] = metadata["split"]

            features["label"] = metadata["label"]

            results.append(features)

        except Exception as error:

            errors.append({

                "participant_id": participant_id,

                "error": str(error)

            })

    if results:

        dataframe = pd.DataFrame(results)

        columns = ["participant_id"] + [
            column
            for column in dataframe.columns
            if column != "participant_id"
        ]

        dataframe = dataframe[columns]

        dataframe.to_csv(
            OUTPUT_FILE,
            index=False
        )

    if errors:

        pd.DataFrame(errors).to_csv(
            ERROR_FILE,
            index=False
        )

    print("\n" + "=" * 60)

    print("ACOUSTIC FEATURE EXTRACTION SUMMARY")

    print("=" * 60)

    print("Successfully processed:", len(results))

    print("Errors:", len(errors))

    print("Output:", OUTPUT_FILE)

    if errors:
        print("Error report:", ERROR_FILE)

    print("\nENGLISH LU ACOUSTIC FEATURE EXTRACTION FINISHED")


if __name__ == "__main__":

    main()
