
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

AUDIO_DIR = PROJECT_ROOT / "dataset" / "processed" / "ADReSS" / "audio"
CHAT_DIR = PROJECT_ROOT / "dataset" / "raw" / "ADReSS"
MANIFEST_PATH = PROJECT_ROOT / "dataset" / "manifests" / "adress_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "ADReSS" / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "acoustic_features.csv"

# ============================================================
# CHAT PARTICIPANT UTTERANCE EXTRACTION
# ============================================================

TIMESTAMP_PATTERN = re.compile(r"(\d+)_(\d+)")


def extract_participant_intervals(chat_path):
    """
    Extract only participant (*PAR) utterance timestamps
    and text from a CHAT transcript.
    """

    intervals = []
    current_speaker = None
    current_text = []

    def save_current():
        if current_speaker != "PAR" or not current_text:
            return

        text = " ".join(current_text)
        matches = list(TIMESTAMP_PATTERN.finditer(text))

        if not matches:
            return

        match = matches[-1]
        start_ms = int(match.group(1))
        end_ms = int(match.group(2))

        if end_ms > start_ms:
            utterance_text = text[:match.start()].strip()
            intervals.append({
                "start": start_ms / 1000,
                "end": end_ms / 1000,
                "text": utterance_text
            })

    with open(chat_path, "r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            if line.startswith("*"):
                save_current()

                current_text = []

                speaker_match = re.match(r"\*([^:]+):\s*(.*)", line)

                if speaker_match:
                    current_speaker = speaker_match.group(1).upper()
                    current_text.append(speaker_match.group(2))

            elif line.startswith("%") or line.startswith("@"):
                continue

            elif current_speaker == "PAR":
                current_text.append(line)

        save_current()

    return intervals


# ============================================================
# ACOUSTIC FEATURE EXTRACTION
# ============================================================

def extract_features(audio_path, chat_path):

    audio, sample_rate = sf.read(audio_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    intervals = extract_participant_intervals(chat_path)

    segments = []
    participant_text = []
    pauses = []

    for interval in intervals:

        start_sample = int(interval["start"] * sample_rate)
        end_sample = int(interval["end"] * sample_rate)

        start_sample = max(0, start_sample)
        end_sample = min(len(audio), end_sample)

        if end_sample <= start_sample:
            continue

        segment = audio[start_sample:end_sample]

        if len(segment) < int(0.25 * sample_rate):
            continue

        segments.append(segment)
        participant_text.append(interval["text"])

    if not segments:
        raise ValueError("No valid participant audio intervals found.")

    # Calculate gaps between participant utterances
    valid_intervals = []

    for interval in intervals:
        if interval["end"] > interval["start"]:
            valid_intervals.append(interval)

    for i in range(1, len(valid_intervals)):
        gap = valid_intervals[i]["start"] - valid_intervals[i - 1]["end"]

        if gap > 0:
            pauses.append(gap)

    pitch_values = []
    intensity_values = []
    zcr_values = []
    spectral_centroid_values = []
    rms_values = []
    rolloff_values = []

    speech_duration = 0

    for segment in segments:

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
        zcr = librosa.feature.zero_crossing_rate(
            y=segment
        )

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

    full_text = " ".join(participant_text)

    words = re.findall(r"\b[\w']+\b", full_text)

    def safe_mean(values):
        return float(np.mean(values)) if len(values) else 0.0

    def safe_std(values):
        return float(np.std(values)) if len(values) else 0.0

    return {
        "speech_duration_seconds": speech_duration,
        "number_of_utterances": len(segments),
        "word_count": len(words),
        "speaking_rate_words_per_second": (
            len(words) / speech_duration if speech_duration > 0 else 0
        ),
        "mean_pause_duration_seconds": safe_mean(pauses),
        "total_pause_duration_seconds": float(np.sum(pauses)),
        "mean_pitch_hz": safe_mean(pitch_values),
        "std_pitch_hz": safe_std(pitch_values),
        "mean_intensity_db": safe_mean(intensity_values),
        "std_intensity_db": safe_std(intensity_values),
        "mean_zero_crossing_rate": safe_mean(zcr_values),
        "mean_spectral_centroid": safe_mean(spectral_centroid_values),
        "mean_rms_energy": safe_mean(rms_values),
        "mean_spectral_rolloff": safe_mean(rolloff_values)
    }


# ============================================================
# MAIN PROCESS
# ============================================================

def main():

    print("=" * 60)
    print("ADReSS ACOUSTIC FEATURE EXTRACTION")
    print("=" * 60)

    audio_files = {
        path.stem.upper(): path
        for path in AUDIO_DIR.rglob("*.wav")
    }

    chat_files = {
        path.stem.upper(): path
        for path in CHAT_DIR.rglob("*.cha")
    }

    print(f"Audio files found: {len(audio_files)}")
    print(f"CHAT transcripts found: {len(chat_files)}")

    manifest = pd.read_csv(MANIFEST_PATH)

    # Find the participant ID column in the manifest
    possible_id_columns = [
        "participant_id", "participant", "speaker_id",
        "subject_id", "id", "filename"
    ]

    id_column = next(
        (col for col in possible_id_columns if col in manifest.columns),
        None
    )

    if id_column is None:
        raise ValueError(
            "Could not identify participant ID column in manifest. "
            f"Available columns: {list(manifest.columns)}"
        )

    manifest[id_column] = (
        manifest[id_column].astype(str).str.upper().str.replace(
            r"\.(WAV|CHA|TXT)$", "", regex=True
        )
    )

    manifest_lookup = manifest.set_index(id_column).to_dict("index")

    results = []
    errors = []

    for participant_id in tqdm(sorted(audio_files)):

        try:

            if participant_id not in chat_files:
                raise FileNotFoundError("Matching CHAT transcript not found.")

            if participant_id not in manifest_lookup:
                raise ValueError("Participant not found in ADReSS manifest.")

            features = extract_features(
                audio_files[participant_id],
                chat_files[participant_id]
            )

            features["participant_id"] = participant_id

            metadata = manifest_lookup[participant_id]

            for column in ["split", "label"]:
                if column in metadata:
                    features[column] = metadata[column]

            results.append(features)

        except Exception as error:
            errors.append({
                "participant_id": participant_id,
                "error": str(error)
            })

    if results:

        dataframe = pd.DataFrame(results)

        columns = ["participant_id"] + [
            col for col in dataframe.columns
            if col != "participant_id"
        ]

        dataframe = dataframe[columns]

        dataframe.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("ACOUSTIC FEATURE EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"Successfully processed: {len(results)}")
    print(f"Errors: {len(errors)}")

    print(f"\nOutput file:\n{OUTPUT_FILE}")

    if errors:
        error_file = OUTPUT_DIR / "acoustic_feature_errors.csv"
        pd.DataFrame(errors).to_csv(error_file, index=False)
        print(f"\nError details saved to:\n{error_file}")

    print("\nACOUSTIC FEATURE EXTRACTION FINISHED")


if __name__ == "__main__":
    main()
