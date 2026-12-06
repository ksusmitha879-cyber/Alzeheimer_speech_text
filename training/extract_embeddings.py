
from pathlib import Path

import pandas as pd
import torch
import whisper

from transformers import AutoTokenizer, AutoModel

from models.audio_encoder import WhisperAudioEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "dataset" / "processed" / "ADReSS"
MANIFEST_ROOT = PROJECT_ROOT / "dataset" / "manifests"

AUDIO_DIR = DATA_ROOT / "participant_audio"
TRANSCRIPT_DIR = DATA_ROOT / "reference_transcripts"

OUTPUT_DIR = DATA_ROOT / "cached_embeddings"

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS
MAX_TEXT_LENGTH = 512

DEVICE = torch.device("cpu")


def extract_audio_features(audio_path):

    audio = whisper.load_audio(str(audio_path))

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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_paths = [
        MANIFEST_ROOT / "adress_train.csv",
        MANIFEST_ROOT / "adress_validation.csv"
    ]

    manifest = pd.concat(
        [pd.read_csv(path) for path in manifest_paths],
        ignore_index=True
    )

    print("Participants to process:", len(manifest))

    # Load frozen Whisper encoder
    audio_encoder = WhisperAudioEncoder(
        model_name="small",
        freeze=True
    ).to(DEVICE)

    audio_encoder.eval()

    # Load BERT tokenizer and encoder
    tokenizer = AutoTokenizer.from_pretrained(
        "bert-base-uncased"
    )

    text_encoder = AutoModel.from_pretrained(
        "bert-base-uncased"
    ).to(DEVICE)

    text_encoder.eval()

    for parameter in text_encoder.parameters():
        parameter.requires_grad = False

    for index, row in manifest.iterrows(): 
        participant_id = row["participant_id"]

        output_path = (
            OUTPUT_DIR / f"{participant_id}.pt"
        )

        if output_path.exists():
            print("Already exists:", participant_id)
            continue

        audio_path = (
            AUDIO_DIR / f"{participant_id}.wav"
        )

        transcript_path = (
            TRANSCRIPT_DIR / f"{participant_id}.txt"
        )

        print(
            f"Processing {index + 1}/{len(manifest)}:",
            participant_id
        )

        # Extract Whisper embeddings
        audio_features = extract_audio_features(
            audio_path
        ).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():

            audio_embeddings = audio_encoder(
                audio_features
            )

        # Read and tokenize reference transcript
        transcript = transcript_path.read_text(
            encoding="utf-8"
        )

        tokens = tokenizer(
            transcript,
            max_length=MAX_TEXT_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        with torch.inference_mode():

            text_output = text_encoder(
                input_ids=tokens["input_ids"].to(DEVICE),
                attention_mask=tokens["attention_mask"].to(DEVICE)
            )

        text_embeddings = text_output.last_hidden_state

        # Convert label
        if row["label"] == "AD":
            label = 1.0
        elif row["label"] == "HC":
            label = 0.0
        else:
            raise ValueError(
                f"Unexpected label: {row['label']}"
            )

        # Save cached embeddings
        torch.save(
            {
                "participant_id": participant_id,
                "audio_embeddings": audio_embeddings.squeeze(0).cpu(),
                "text_embeddings": text_embeddings.squeeze(0).cpu(),
                "attention_mask": tokens["attention_mask"].squeeze(0),
                "label": torch.tensor(label, dtype=torch.float32)
            },
            output_path
        )

    print("\nEmbedding extraction completed.")


if __name__ == "__main__":
    main()
