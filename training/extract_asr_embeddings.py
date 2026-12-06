
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "dataset" / "processed" / "ADReSS"
MANIFEST_ROOT = PROJECT_ROOT / "dataset" / "manifests"

ORIGINAL_CACHE = DATA_ROOT / "cached_embeddings"
ASR_TRANSCRIPT_DIR = DATA_ROOT / "asr_transcripts"
OUTPUT_DIR = DATA_ROOT / "cached_embeddings_asr"

MAX_TEXT_LENGTH = 512
DEVICE = torch.device("cpu")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_paths = [
        MANIFEST_ROOT / "adress_train.csv",
        MANIFEST_ROOT / "adress_validation.csv"
    ]

    manifest = pd.concat(
        [pd.read_csv(path) for path in manifest_paths],
        ignore_index=True
    )

    print("Participants:", len(manifest))
    print("Loading BERT tokenizer and model...")

    tokenizer = AutoTokenizer.from_pretrained(
        "bert-base-uncased"
    )

    text_encoder = AutoModel.from_pretrained(
        "bert-base-uncased"
    ).to(DEVICE)

    text_encoder.eval()

    for parameter in text_encoder.parameters():
        parameter.requires_grad = False

    print("\nExtracting ASR-based text embeddings...")

    errors = []

    for index, row in manifest.iterrows():

        participant_id = row["participant_id"]

        original_path = ORIGINAL_CACHE / f"{participant_id}.pt"
        transcript_path = ASR_TRANSCRIPT_DIR / f"{participant_id}.txt"
        output_path = OUTPUT_DIR / f"{participant_id}.pt"

        print(
            f"Processing {index + 1}/{len(manifest)}:",
            participant_id
        )

        try:

            if not original_path.exists():
                raise FileNotFoundError(original_path)

            if not transcript_path.exists():
                raise FileNotFoundError(transcript_path)

            original_data = torch.load(
                original_path,
                map_location="cpu",
                weights_only=True
            )

            transcript = transcript_path.read_text(
                encoding="utf-8"
            ).strip()

            if not transcript:
                print("WARNING: Empty ASR transcript for", participant_id)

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

            new_data = {
                "participant_id": participant_id,

                # Reuse the exact original audio embeddings.
                "audio_embeddings": original_data[
                    "audio_embeddings"
                ].clone(),

                # Replace only the text embeddings.
                "text_embeddings": (
                    text_output.last_hidden_state.squeeze(0).cpu()
                ),

                "attention_mask": (
                    tokens["attention_mask"].squeeze(0).cpu()
                ),

                "label": original_data["label"].clone()
            }

            torch.save(new_data, output_path)

        except Exception as error:

            errors.append((participant_id, str(error)))
            print("ERROR:", error)

    print("\nASR embedding extraction completed.")
    print("Successful files:", len(list(OUTPUT_DIR.glob("*.pt"))))
    print("Errors:", len(errors))

    if errors:
        for participant_id, error in errors:
            print(participant_id, error)


if __name__ == "__main__":
    main()
