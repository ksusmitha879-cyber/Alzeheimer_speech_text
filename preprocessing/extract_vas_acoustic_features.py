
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

MANIFEST_PATH = PROJECT_ROOT / "dataset" / "manifests" / "vas_manifest.csv"

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "VAS" / "features"
)

OUTPUT_FILE = OUTPUT_DIR / "vas_acoustic_features.csv"


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def safe_mean(values):
    return float(np.mean(values)) if len(values) else 0.0


def safe_std(values):
    return float(np.std(values)) if len(values) else 0.0


def extract_features(audio_path, transcript_path):

    audio, sample_rate = sf.read(audio_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if len(audio) == 0:
        raise ValueError("Audio recording is empty.")

    duration = len(audio) / sample_rate

    # Read transcript and count words
    transcript = transcript_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    words = re.findall(r"\b[\w']+\b", transcript)

    # Whole-recording acoustic measurements
    sound = parselmouth.Sound(
        audio,
        sampling_frequency=sample_rate
    )

    # Pitch
    pitch = sound.to_pitch(
        time_step=0.01,
        pitch_floor=75,
        pitch_ceiling=500
    )

    pitch_values = pitch.selected_array["frequency"]
    pitch_values = pitch_values[pitch_values > 0]

    # Intensity
    intensity = sound.to_intensity(
        minimum_pitch=75,
        time_step=0.01
    )

    intensity_values = intensity.values.flatten()

    # Librosa features
    zcr = librosa.feature.zero_crossing_rate(y=audio)

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sample_rate
    )

    rms = librosa.feature.rms(y=audio)

    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sample_rate
    )

    return {
        "recording_duration_seconds": duration,
        "word_count": len(words),
        "speaking_rate_words_per_second": (
            len(words) / duration if duration > 0 else 0.0
        ),
        "mean_pitch_hz": safe_mean(pitch_values),
        "std_pitch_hz": safe_std(pitch_values),
        "mean_intensity_db": safe_mean(intensity_values),
        "std_intensity_db": safe_std(intensity_values),
        "mean_zero_crossing_rate": safe_mean(zcr.flatten()),
        "mean_spectral_centroid": safe_mean(centroid.flatten()),
        "mean_rms_energy": safe_mean(rms.flatten()),
        "mean_spectral_rolloff": safe_mean(rolloff.flatten())
    }


# ============================================================
# MAIN PROCESS
# ============================================================

def main():

    print("=" * 60)
    print("VAS ACOUSTIC FEATURE EXTRACTION")
    print("=" * 60)

    manifest = pd.read_csv(MANIFEST_PATH)

    results = []
    errors = []

    for _, row in tqdm(
        manifest.iterrows(),
        total=len(manifest)
    ):

        participant_id = str(row["participant_id"])

        try:

            audio_path = Path(row["audio_path"])
            transcript_path = Path(row["transcript_path"])

            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Audio not found: {audio_path}"
                )

            if not transcript_path.exists():
                raise FileNotFoundError(
                    f"Transcript not found: {transcript_path}"
                )

            features = extract_features(
                audio_path,
                transcript_path
            )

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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if results:

        feature_df = pd.DataFrame(results)

        metadata_columns = [
            "participant_id",
            "dataset",
            "split",
            "label"
        ]

        feature_columns = [
            col for col in feature_df.columns
            if col not in metadata_columns
        ]

        feature_df = feature_df[
            metadata_columns + feature_columns
        ]

        feature_df.to_csv(
            OUTPUT_FILE,
            index=False
        )

    if errors:

        error_file = OUTPUT_DIR / "vas_acoustic_errors.csv"

        pd.DataFrame(errors).to_csv(
            error_file,
            index=False
        )

    print("\nEXTRACTION SUMMARY")
    print(f"Manifest participants: {len(manifest)}")
    print(f"Successfully processed: {len(results)}")
    print(f"Errors: {len(errors)}")

    if results:
        print(f"Feature file: {OUTPUT_FILE}")

    if errors:
        print(f"Error file: {OUTPUT_DIR / 'vas_acoustic_errors.csv'}")

    print("\nVAS ACOUSTIC FEATURE EXTRACTION FINISHED")


if __name__ == "__main__":
    main()
