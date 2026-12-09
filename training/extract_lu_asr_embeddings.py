from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "dataset" / "processed" / "English_Lu"
MANIFEST_PATH = PROJECT_ROOT / "dataset" / "manifests" / "lu_manifest.csv"

AUDIO_CACHE_DIR = DATA_ROOT / "cached_audio_embeddings"
ASR_TRANSCRIPT_DIR = DATA_ROOT / "asr_transcripts"
OUTPUT_DIR = DATA_ROOT / "cached_embeddings_asr"

DEVICE = torch.device("cpu")
MAX_TEXT_LENGTH = 512

LABEL_MAP = {"HC": 0, "AD": 1}


def main():

    print("Starting English Lu ASR embedding extraction...")

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"participant_id": str}
    )

    manifest = manifest[
        (manifest["dataset"] == "English_Lu") &
        (manifest["split"] == "external")
    ].copy()

    if len(manifest) != 42:
        raise ValueError(
            f"Expected 42 participants, found {len(manifest)}"
        )

    if manifest["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant IDs found.")

    if not set(manifest["label"].unique()).issubset(LABEL_MAP):
        raise ValueError("Unexpected labels in manifest.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_files = list(OUTPUT_DIR.glob("*.pt"))

    if existing_files:
        raise FileExistsError(
            f"Output cache already contains {len(existing_files)} files. "
            "Stopping to prevent overwriting."
        )

    print("Participants:", len(manifest))
    print("Loading BERT tokenizer and encoder...")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    encoder = AutoModel.from_pretrained("bert-base-uncased").to(DEVICE)
    encoder.eval()

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    successful = 0
    errors = []

    for index, row in manifest.reset_index(drop=True).iterrows():

        participant_id = str(row["participant_id"])
        expected_label = LABEL_MAP[row["label"]]

        audio_path = AUDIO_CACHE_DIR / f"{participant_id}.pt"
        transcript_path = ASR_TRANSCRIPT_DIR / f"{participant_id}.txt"
        output_path = OUTPUT_DIR / f"{participant_id}.pt"

        print(f"\nProcessing {index + 1}/42: {participant_id}")

        try:

            if not audio_path.exists():
                raise FileNotFoundError(audio_path)

            if not transcript_path.exists():
                raise FileNotFoundError(transcript_path)

            audio_data = torch.load(
                audio_path,
                map_location="cpu",
                weights_only=True
            )

            if str(audio_data["participant_id"]) != participant_id:
                raise ValueError("Audio participant ID mismatch.")

            cached_label = int(audio_data["label"].item())

            if cached_label != expected_label:
                raise ValueError("Audio cache label mismatch.")

            transcript = transcript_path.read_text(
                encoding="utf-8"
            ).strip()

            if not transcript:
                raise ValueError("ASR transcript is empty.")

            tokens = tokenizer(
                transcript,
                max_length=MAX_TEXT_LENGTH,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            with torch.inference_mode():

                output = encoder(
                    input_ids=tokens["input_ids"].to(DEVICE),
                    attention_mask=tokens["attention_mask"].to(DEVICE)
                )

            new_data = {
                "participant_id": participant_id,
                "audio_embeddings": audio_data[
                    "audio_embeddings"
                ].clone(),
                "text_embeddings": (
                    output.last_hidden_state.squeeze(0).cpu()
                ),
                "attention_mask": (
                    tokens["attention_mask"].squeeze(0).cpu()
                ),
                "label": audio_data["label"].clone()
            }

            if new_data["text_embeddings"].shape != (512, 768):
                raise ValueError("Unexpected text embedding dimensions.")

            torch.save(new_data, output_path)

            successful += 1
            print("Saved:", output_path.name)

        except Exception as error:
            errors.append((participant_id, str(error)))
            print("ERROR:", error)

    print("\n" + "=" * 50)
    print("ENGLISH LU ASR EMBEDDING EXTRACTION SUMMARY")
    print("=" * 50)
    print("Expected:", len(manifest))
    print("Successful:", successful)
    print("Errors:", len(errors))

    for participant_id, error in errors:
        print(participant_id, error)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
