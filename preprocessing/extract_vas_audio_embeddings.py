
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import whisper

from models.audio_encoder import WhisperAudioEncoder


MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "vas_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "VAS"
    / "cached_audio_embeddings"
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

DEVICE = torch.device("cpu")


def main():

    print("Loading VAS manifest...")

    manifest = pd.read_csv(MANIFEST_PATH)

    print("Total participants:", len(manifest))
    print("\nOriginal label counts:")
    print(manifest["label"].value_counts())

    required_columns = [
        "participant_id",
        "label",
        "audio_path"
    ]

    for column in required_columns:
        if column not in manifest.columns:
            raise ValueError(
                f"Missing manifest column: {column}"
            )

    # Retain only healthy and dementia participants.
    manifest = manifest[
        manifest["label"].isin(["H", "D"])
    ].copy()

    if manifest["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant IDs found.")

    if len(manifest) != 65:
        raise ValueError(
            f"Expected 65 H/D participants, found {len(manifest)}"
        )

    if set(manifest["label"].unique()) != {"H", "D"}:
        raise ValueError("Expected both H and D labels.")

    print("\nParticipants selected:", len(manifest))
    print(manifest["label"].value_counts())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading frozen Whisper-small encoder...")

    audio_encoder = WhisperAudioEncoder(
        model_name="small",
        freeze=True
    ).to(DEVICE)

    audio_encoder.eval()

    successful = 0
    skipped = 0
    errors = []

    for index, row in manifest.iterrows():

        participant_id = str(row["participant_id"])
        diagnosis = str(row["label"]).strip().upper()

        audio_path = Path(row["audio_path"])

        output_path = (
            OUTPUT_DIR / f"{participant_id}.pt"
        )

        print(
            f"\nProcessing {index + 1}/{len(manifest)}:",
            participant_id
        )

        try:

            if output_path.exists():
                print("Already exists; skipping.")
                skipped += 1
                continue

            if not audio_path.exists():
                raise FileNotFoundError(audio_path)

            if diagnosis == "H":
                numeric_label = 0.0
            elif diagnosis == "D":
                numeric_label = 1.0
            else:
                raise ValueError(
                    f"Unexpected label: {diagnosis}"
                )

            # Whisper loads audio as mono, 16 kHz.
            audio = whisper.load_audio(str(audio_path))

            if len(audio) == 0:
                raise ValueError("Audio file is empty.")

            # Split into 30-second chunks.
            chunks = [
                audio[i:i + CHUNK_SAMPLES]
                for i in range(0, len(audio), CHUNK_SAMPLES)
            ]

            chunk_embeddings = []

            # Process one chunk at a time to reduce memory use.
            for chunk_index, chunk in enumerate(chunks):

                mel = whisper.log_mel_spectrogram(
                    chunk,
                    n_mels=80
                )

                mel = whisper.pad_or_trim(
                    mel,
                    length=3000
                )

                mel = mel.unsqueeze(0).unsqueeze(0).to(DEVICE)

                with torch.inference_mode():
                    embedding = audio_encoder(mel)

                chunk_embeddings.append(
                    embedding.squeeze(0).cpu()
                )

                del mel, embedding

            # Join chunk sequences into one participant sequence.
            audio_embeddings = torch.cat(
                chunk_embeddings,
                dim=0
            )

            torch.save(
                {
                    "participant_id": participant_id,
                    "audio_embeddings": audio_embeddings,
                    "label": torch.tensor(
                        numeric_label,
                        dtype=torch.float32
                    )
                },
                output_path
            )

            successful += 1

            print("Chunks:", len(chunks))
            print(
                "Embedding shape:",
                tuple(audio_embeddings.shape)
            )
            print("Saved:", output_path.name)

        except Exception as error:

            errors.append(
                f"{participant_id}: {error}"
            )

            print("ERROR:", error)

    print("\n===================================")
    print("VAS AUDIO EMBEDDING SUMMARY")
    print("===================================")

    print("Selected participants:", len(manifest))
    print("Successfully processed:", successful)
    print("Already existing/skipped:", skipped)
    print("Errors:", len(errors))
    print("Output directory:", OUTPUT_DIR)

    for error in errors:
        print(error)


if __name__ == "__main__":
    main()
