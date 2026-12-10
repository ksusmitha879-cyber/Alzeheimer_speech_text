

import random
import re
import sys

from pathlib import Path

import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "lu_manifest.csv"
)

TRANSCRIPT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "English_Lu" / "transcript"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "English_Lu"
    / "cached_embeddings"
)

MODEL_NAME = "bert-base-uncased"
MAX_TEXT_LENGTH = 512

DEVICE = torch.device("cpu")


def main():

    manifest = pd.read_csv(MANIFEST_PATH)

    print("Participants:", len(manifest))
    print("Labels:")
    print(manifest["label"].value_counts())

    if len(manifest) != 42:
        raise ValueError(
            f"Expected 42 participants, found {len(manifest)}"
        )

    if set(manifest["label"].unique()) != {"HC", "AD"}:
        raise ValueError("Unexpected labels in English Lu manifest.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    text_encoder = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    text_encoder.eval()

    for parameter in text_encoder.parameters():
        parameter.requires_grad = False

    for index, row in manifest.iterrows():

        participant_id = str(row["participant_id"])

        transcript_path = TRANSCRIPT_DIR / f"{participant_id}.txt"
        output_path = OUTPUT_DIR / f"{participant_id}.pt"

        if output_path.exists():
            print("Already exists:", participant_id)
            continue

        if not transcript_path.exists():
            raise FileNotFoundError(transcript_path)

        transcript = transcript_path.read_text(encoding="utf-8")

        if not transcript.strip():
            raise ValueError(
                f"Empty transcript: {participant_id}"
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

        if row["label"] == "AD":
            label = 1.0
        elif row["label"] == "HC":
            label = 0.0
        else:
            raise ValueError(
                f"Unexpected label: {row['label']}"
            )

        torch.save(
            {
                "participant_id": participant_id,
                "text_embeddings": (
                    text_output.last_hidden_state.squeeze(0).cpu()
                ),
                "attention_mask": (
                    tokens["attention_mask"].squeeze(0).cpu()
                ),
                "label": torch.tensor(
                    label, dtype=torch.float32
                )
            },
            output_path
        )

        print(
            f"Processed {index + 1}/{len(manifest)}: "
            f"{participant_id}"
        )

    print("\nEnglish Lu text embedding extraction completed.")


if __name__ == "__main__":
    main()
