
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import whisper

from models.audio_encoder import WhisperAudioEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "English_Lu" / "participant_audio"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "lu_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "English_Lu" / "cached_audio_embeddings"
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS
DEVICE = torch.device("cpu")


def extract_audio_features(audio_path):

    audio = whisper.load_audio(str(audio_path))

    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    chunks = [
        audio[i:i + CHUNK_SAMPLES]
        for i in range(0, len(audio), CHUNK_SAMPLES)
    ]

    mel_features = []

    for chunk in chunks:

        mel = whisper.log_mel_spectrogram(
            chunk,
            n_mels=80
        )

        mel = whisper.pad_or_trim(
            mel,
            length=3000
        )

        mel_features.append(mel)

    return torch.stack(mel_features)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)

    print("English Lu participants:", len(manifest))

    audio_encoder = WhisperAudioEncoder(
        model_name="small",
        freeze=True
    ).to(DEVICE)

    audio_encoder.eval()

    successful = 0
    errors = []

    for index, row in manifest.iterrows():

        participant_id = str(row["participant_id"])
        label = str(row["label"])

        audio_path = AUDIO_DIR / f"{participant_id}.wav"

        output_path = (
            OUTPUT_DIR / f"{participant_id}.pt"
        )

        print(
            f"Processing {index + 1}/{len(manifest)}:",
            participant_id
        )

        try:

            if label == "AD":
                numeric_label = 1.0

            elif label == "HC":
                numeric_label = 0.0

            else:
                raise ValueError(
                    f"Unexpected label: {label}"
                )

            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Audio missing: {audio_path}"
                )

            if output_path.exists():
                print("Already exists; skipping:", participant_id)
                successful += 1
                continue

            audio_features = extract_audio_features(
                audio_path
            ).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():

                audio_embeddings = audio_encoder(
                    audio_features
                )

            torch.save(
                {
                    "participant_id": participant_id,
                    "audio_embeddings": (
                        audio_embeddings.squeeze(0).cpu()
                    ),
                    "label": torch.tensor(
                        numeric_label,
                        dtype=torch.float32
                    )
                },
                output_path
            )

            successful += 1

        except Exception as error:

            errors.append(
                f"{participant_id}: {error}"
            )

    print("\nENGLISH LU AUDIO EMBEDDING SUMMARY")
    print("Successfully processed:", successful)
    print("Errors:", len(errors))
    print("Output directory:", OUTPUT_DIR)

    for error in errors:
        print(error)


if __name__ == "__main__":
    main()
