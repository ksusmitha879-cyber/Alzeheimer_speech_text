
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "vas_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "VAS" / "cached_embeddings"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "bert-base-uncased"
MAX_TEXT_LENGTH = 512
DEVICE = torch.device("cpu")


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

df = pd.read_csv(MANIFEST_PATH)

required_columns = [
    "participant_id",
    "label",
    "transcript_path",
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required manifest column: {column}"
        )

print("Original label counts:")
print(df["label"].value_counts())

# Select Healthy and Dementia participants.
# Exclude MCI.

df["label"] = df["label"].astype(str).str.strip().str.upper()

df = df[df["label"].isin(["H", "D"])].copy()

print("\nSelected participants:", len(df))
print("Selected label counts:")
print(df["label"].value_counts())

if len(df) != 65:
    raise ValueError(
        f"Expected 65 H/D participants, found {len(df)}"
    )


# --------------------------------------------------
# LOAD FROZEN BERT MODEL
# --------------------------------------------------

print("\nLoading BERT tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

text_encoder = AutoModel.from_pretrained(MODEL_NAME)

text_encoder.to(DEVICE)
text_encoder.eval()

for parameter in text_encoder.parameters():
    parameter.requires_grad = False

print("BERT loaded successfully.")


# --------------------------------------------------
# EXTRACT TEXT EMBEDDINGS
# --------------------------------------------------

successful = 0
skipped = 0
errors = 0

for index, row in enumerate(
    df.itertuples(index=False), start=1
):

    participant_id = str(row.participant_id).strip()
    label_name = str(row.label).strip().upper()

    transcript_path = Path(str(row.transcript_path))

    output_path = OUTPUT_DIR / f"{participant_id}.pt"

    print(
        f"\nProcessing {index}/{len(df)}: "
        f"{participant_id}"
    )

    # Preserve existing embeddings.
    if output_path.exists():
        print("Already exists. Skipping.")
        skipped += 1
        continue

    try:
        if not transcript_path.is_absolute():
            transcript_path = PROJECT_ROOT / transcript_path

        if not transcript_path.exists():
            raise FileNotFoundError(
                f"Transcript not found: {transcript_path}"
            )

        with open(
            transcript_path,
            "r",
            encoding="utf-8"
        ) as file:
            transcript = file.read().strip()

        if not transcript:
            raise ValueError("Transcript is empty.")

        tokens = tokenizer(
            transcript,
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LENGTH,
            return_tensors="pt",
        )

        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)

        with torch.inference_mode():
            text_output = text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        text_embeddings = (
            text_output.last_hidden_state.squeeze(0).cpu()
        )

        attention_mask_saved = (
            tokens["attention_mask"].squeeze(0).cpu()
        )

        numeric_label = 0 if label_name == "H" else 1

        torch.save(
            {
                "participant_id": participant_id,
                "text_embeddings": text_embeddings,
                "attention_mask": attention_mask_saved,
                "label": torch.tensor(
                    numeric_label,
                    dtype=torch.float32
                ),
            },
            output_path,
        )

        successful += 1

        print("Saved:", output_path.name)
        print("Embedding shape:", text_embeddings.shape)

    except Exception as error:
        errors += 1
        print("ERROR:", participant_id, error)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n========== VAS TEXT EMBEDDING SUMMARY ==========")

print("Selected participants:", len(df))
print("Successfully saved:", successful)
print("Already existed / skipped:", skipped)
print("Errors:", errors)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nExpected embedding shape: (512, 768)")
print("Expected attention mask shape: (512,)")

print("\nProcessing completed.")
