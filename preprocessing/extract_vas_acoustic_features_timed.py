
from pathlib import Path
import re
import zipfile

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

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "vas_manifest.csv"
)

TRANSCRIPT_ZIP = (
    PROJECT_ROOT
    / "dataset" / "raw" / "VAS" / "transcript" / "transcripts.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset" / "processed" / "VAS" / "features_timed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "vas_acoustic_features_timed.csv"
ERROR_FILE = OUTPUT_DIR / "vas_acoustic_errors_timed.csv"

MIN_SEGMENT_SECONDS = 0.25

TIMESTAMP_PATTERN = re.compile(r"(\d+)_(\d+)")


# ============================================================
# CHAT PARTICIPANT INTERVAL EXTRACTION
# ============================================================

def extract_vas_participant_intervals(chat_text):

    intervals = []

    for line in chat_text.splitlines():

        if not line.startswith("*PAR:"):
            continue

        text = re.sub(r"^\*PAR:\s*", "", line).strip()

        matches = list(TIMESTAMP_PATTERN.finditer(text))

        if not matches:
            continue

        match = matches[-1]

        start_ms = int(match.group(1))
        end_ms = int(match.group(2))

        if end_ms <= start_ms:
            continue

        utterance_text = text[:match.start()].strip()

        intervals.append({
            "start": start_ms / 1000,
            "end": end_ms / 1000,
            "text": utterance_text
        })

    return intervals


# ============================================================
# WORD COUNT
# ============================================================

def count_words(text):

    words = re.findall(r"\b[\w']+\b", text)

    words = [
        word for word in words
        if word.lower() not in {"xxx", "www"}
    ]

    return len(words)


# ============================================================
# SAFE STATISTICS
# ============================================================

def safe_mean(values):
    return float(np.mean(values)) if len(values) else 0.0


def safe_std(values):
    return float(np.std(values)) if len(values) else 0.0


# ============================================================
# ACOUSTIC FEATURE EXTRACTION
# ============================================================

def extract_features(audio_path, chat_text):

    audio, sample_rate = sf.read(audio_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    recording_duration = len(audio) / sample_rate

    intervals = extract_vas_participant_intervals(chat_text)

    retained_segments = []
    retained_intervals = []

    short_interval_count = 0
    invalid_interval_count = 0

    total_timestamped_words = 0

    for interval in intervals:

        start_sample = int(round(interval["start"] * sample_rate))
        end_sample = int(round(interval["end"] * sample_rate))

        start_sample = max(0, start_sample)
        end_sample = min(len(audio), end_sample)

        if end_sample <= start_sample:
            invalid_interval_count += 1
            continue

        segment = audio[start_sample:end_sample]

        if len(segment) < int(MIN_SEGMENT_SECONDS * sample_rate):
            short_interval_count += 1
            continue

        retained_segments.append(segment)

        retained_intervals.append({
            "start": start_sample / sample_rate,
            "end": end_sample / sample_rate
        })

        total_timestamped_words += count_words(interval["text"])

    if not retained_segments:
        raise ValueError("No valid participant audio segments found.")

    # --------------------------------------------------------
    # Inter-utterance gaps
    # --------------------------------------------------------

    inter_utterance_gaps = []

    for i in range(1, len(retained_intervals)):

        gap = (
            retained_intervals[i]["start"]
            - retained_intervals[i - 1]["end"]
        )

        if gap > 0:
            inter_utterance_gaps.append(gap)

    # --------------------------------------------------------
    # Acoustic measurements
    # --------------------------------------------------------

    pitch_values = []
    intensity_values = []
    zcr_values = []
    spectral_centroid_values = []
    rms_values = []
    rolloff_values = []

    speech_duration = 0.0

    for segment in retained_segments:

        speech_duration += len(segment) / sample_rate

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

        pitch_array = pitch.selected_array["frequency"]
        pitch_array = pitch_array[pitch_array > 0]

        if len(pitch_array) > 0:
            pitch_values.extend(pitch_array.tolist())

        # Intensity
        intensity = sound.to_intensity(
            minimum_pitch=75,
            time_step=0.01
        )

        intensity_array = intensity.values.flatten()

        if len(intensity_array) > 0:
            intensity_values.extend(intensity_array.tolist())

        # Zero-crossing rate
        zcr = librosa.feature.zero_crossing_rate(y=segment)
        zcr_values.extend(zcr.flatten().tolist())

        # Spectral centroid
        centroid = librosa.feature.spectral_centroid(
            y=segment,
            sr=sample_rate
        )

        spectral_centroid_values.extend(
            centroid.flatten().tolist()
        )

        # RMS energy
        rms = librosa.feature.rms(y=segment)
        rms_values.extend(rms.flatten().tolist())

        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(
            y=segment,
            sr=sample_rate
        )

        rolloff_values.extend(rolloff.flatten().tolist())

    # --------------------------------------------------------
    # Feature summary
    # --------------------------------------------------------

    number_of_utterances = len(retained_segments)

    return {
        "recording_duration_seconds": recording_duration,
        "speech_duration_seconds": speech_duration,
        "number_of_utterances": number_of_utterances,
        "word_count": total_timestamped_words,

        "speaking_rate_words_per_second": (
            total_timestamped_words / speech_duration
            if speech_duration > 0 else 0.0
        ),

        "mean_inter_utterance_gap_seconds": safe_mean(
            inter_utterance_gaps
        ),

        "total_inter_utterance_gap_seconds": float(
            np.sum(inter_utterance_gaps)
        ),

        "mean_pitch_hz": safe_mean(pitch_values),
        "std_pitch_hz": safe_std(pitch_values),

        "mean_intensity_db": safe_mean(intensity_values),
        "std_intensity_db": safe_std(intensity_values),

        "mean_zero_crossing_rate": safe_mean(zcr_values),
        "mean_spectral_centroid": safe_mean(
            spectral_centroid_values
        ),
        "mean_rms_energy": safe_mean(rms_values),
        "mean_spectral_rolloff": safe_mean(rolloff_values),

        "timestamped_utterance_count": len(intervals),
        "included_utterance_count": number_of_utterances,
        "short_interval_count": short_interval_count,
        "invalid_interval_count": invalid_interval_count
    }


# ============================================================
# MAIN PROCESS
# ============================================================

def main():

    print("=" * 60)
    print("VAS TIMESTAMP-BASED ACOUSTIC FEATURE EXTRACTION")
    print("=" * 60)

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "participant_id",
        "audio_path",
        "label"
    ]

    for column in required_columns:
        if column not in manifest.columns:
            raise ValueError(
                f"Missing manifest column: {column}"
            )

    # Build transcript lookup from original CHAT ZIP.
    transcript_lookup = {}

    with zipfile.ZipFile(TRANSCRIPT_ZIP, "r") as archive:

        chat_files = [
            name for name in archive.namelist()
            if re.search(r"\d+\.cha$", name)
        ]

        for name in chat_files:

            participant_number = Path(name).stem

            chat_text = archive.read(name).decode(
                "utf-8",
                errors="replace"
            )

            transcript_lookup[participant_number] = chat_text

    print("CHAT transcripts found:", len(transcript_lookup))
    print("Manifest participants:", len(manifest))

    results = []
    errors = []

    for _, row in tqdm(
        manifest.iterrows(),
        total=len(manifest)
    ):

        participant_id = str(row["participant_id"])

        try:

            # VAS001 -> 001
            participant_number = re.sub(
                r"^VAS",
                "",
                participant_id,
                flags=re.IGNORECASE
            )

            if participant_number not in transcript_lookup:
                raise FileNotFoundError(
                    "Matching CHAT transcript not found."
                )

            audio_path = Path(str(row["audio_path"]))

            if not audio_path.is_absolute():
                audio_path = PROJECT_ROOT / audio_path

            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_path}"
                )

            features = extract_features(
                audio_path,
                transcript_lookup[participant_number]
            )

            # Metadata
            features["participant_id"] = participant_id
            features["dataset"] = row["dataset"]
            features["split"] = row["split"]
            features["label"] = row["label"]

            results.append(features)

        except Exception as error:

            errors.append({
                "participant_id": participant_id,
                "error": str(error)
            })

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    if results:

        dataframe = pd.DataFrame(results)

        metadata_columns = [
            "participant_id",
            "dataset",
            "split",
            "label"
        ]

        feature_columns = [
            column for column in dataframe.columns
            if column not in metadata_columns
        ]

        dataframe = dataframe[
            metadata_columns + feature_columns
        ]

        dataframe.to_csv(OUTPUT_FILE, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(ERROR_FILE, index=False)

    print("\n" + "=" * 60)
    print("VAS ACOUSTIC EXTRACTION SUMMARY")
    print("=" * 60)

    print("Successfully processed:", len(results))
    print("Errors:", len(errors))

    print("\nOutput file:")
    print(OUTPUT_FILE)

    if errors:
        print("\nError file:")
        print(ERROR_FILE)

    print("\nVAS TIMED ACOUSTIC EXTRACTION FINISHED")


if __name__ == "__main__":
    main()
