
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

# ------------------------------------------------------------
# PROJECT SETUP
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cached_text_only_model import CachedTextOnlyClassifier
from models.cached_multimodal_model import CachedMultimodalClassifier

# Reuse the already-tested perturbation function.
from experiments.attention_stability_perturbation import perturb_transcript

DEVICE = torch.device("cpu")
SEED = 42

MANIFEST = ROOT / "dataset/manifests/adress_validation.csv"
TRANSCRIPT_DIR = ROOT / "dataset/processed/ADReSS/reference_transcripts"
CACHE_DIR = ROOT / "dataset/processed/ADReSS/cached_embeddings"

TEXT_CHECKPOINT = ROOT / "outputs/checkpoints/best_cached_text_model.pth"
MULTIMODAL_CHECKPOINT = ROOT / "outputs/checkpoints/best_cached_multimodal_model.pth"

OUTPUT_DIR = (
    ROOT / "outputs/results/robustness/transcript_prediction_robustness"
)

PREDICTIONS_PATH = OUTPUT_DIR / "participant_predictions.csv"
SUMMARY_PATH = OUTPUT_DIR / "robustness_metrics.csv"

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 512
PERTURBATION_TYPES = ["deletion", "insertion", "substitution"]
PERTURBATION_LEVELS = [5, 10, 20]


# ------------------------------------------------------------
# REPRODUCIBILITY
# ------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ------------------------------------------------------------
# BERT EMBEDDING EXTRACTION
# ------------------------------------------------------------

def extract_embeddings(text, tokenizer, encoder):

    tokens = tokenizer(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    with torch.inference_mode():
        output = encoder(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
        )

    return (
        output.last_hidden_state.squeeze(0),
        tokens["attention_mask"].squeeze(0),
    )


# ------------------------------------------------------------
# BATCH DIMENSION HELPER
# ------------------------------------------------------------

def add_batch_dimension(tensor, expected_dimensions):

    if tensor.ndim == expected_dimensions - 1:
        tensor = tensor.unsqueeze(0)

    if tensor.ndim != expected_dimensions:
        raise ValueError(
            f"Unexpected tensor dimensions: {tensor.shape}"
        )

    return tensor.to(DEVICE)


# ------------------------------------------------------------
# MODEL PREDICTION
# ------------------------------------------------------------

def predict_text(model, embeddings, mask):

    with torch.inference_mode():
        logits = model(embeddings, mask)

    return torch.sigmoid(logits).item()


def predict_multimodal(model, audio, text, mask):

    with torch.inference_mode():
        logits, _, _ = model(audio, text, mask)

    return torch.sigmoid(logits).item()


# ------------------------------------------------------------
# LOAD METRICS
# ------------------------------------------------------------

def calculate_metrics(group):

    actual = group["actual_label"].astype(int).to_numpy()
    predicted = group["predicted_label"].astype(int).to_numpy()
    probabilities = group["ad_probability"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "participants": len(group),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "specificity": specificity,
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ------------------------------------------------------------
# MAIN EXPERIMENT
# ------------------------------------------------------------

def main():

    print("\nStarting transcript prediction robustness experiment")

    # Never overwrite previous experiment results.
    if PREDICTIONS_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError(
            "Output already exists. No files were overwritten:\n"
            f"{PREDICTIONS_PATH}\n{SUMMARY_PATH}"
        )

    for path in [
        MANIFEST,
        TEXT_CHECKPOINT,
        MULTIMODAL_CHECKPOINT,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)

    if len(manifest) != 22:
        raise ValueError(
            f"Expected 22 validation participants, found {len(manifest)}"
        )

    manifest["numeric_label"] = (
        manifest["label"].map({"HC": 0, "AD": 1})
    )

    if manifest["numeric_label"].isna().any():
        raise ValueError("Unexpected labels in validation manifest.")

    print("Validation participants:", len(manifest))

    # --------------------------------------------------------
    # LOAD TOKENIZER AND BERT
    # --------------------------------------------------------

    print("\nLoading BERT tokenizer and encoder...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    encoder = AutoModel.from_pretrained(MODEL_NAME)
    encoder.to(DEVICE)
    encoder.eval()

    # --------------------------------------------------------
    # LOAD EXISTING CLASSIFIERS
    # --------------------------------------------------------

    print("\nLoading existing text-only model...")

    text_model = CachedTextOnlyClassifier().to(DEVICE)

    text_state = torch.load(
        TEXT_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    text_model.load_state_dict(text_state)
    text_model.eval()

    print("Loading existing multimodal model...")

    multimodal_model = CachedMultimodalClassifier().to(DEVICE)

    multimodal_state = torch.load(
        MULTIMODAL_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    multimodal_model.load_state_dict(multimodal_state)
    multimodal_model.eval()

    prediction_rows = []

    # --------------------------------------------------------
    # PARTICIPANT LOOP
    # --------------------------------------------------------

    for participant_number, row in manifest.iterrows():

        participant_id = str(row["participant_id"])
        actual_label = int(row["numeric_label"])

        print(
            f"\nParticipant {participant_number + 1}/22: "
            f"{participant_id}"
        )

        transcript_path = TRANSCRIPT_DIR / f"{participant_id}.txt"
        cache_path = CACHE_DIR / f"{participant_id}.pt"

        if not transcript_path.exists():
            raise FileNotFoundError(transcript_path)

        if not cache_path.exists():
            raise FileNotFoundError(cache_path)

        original_transcript = transcript_path.read_text(
            encoding="utf-8"
        )

        cached = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True,
        )

        audio_embeddings = add_batch_dimension(
            cached["audio_embeddings"], 3
        )

        # Original condition: use the exact cached embeddings.
        original_text = add_batch_dimension(
            cached["text_embeddings"], 3
        )

        original_mask = add_batch_dimension(
            cached["attention_mask"], 2
        )

        # ----------------------------------------------------
        # ORIGINAL PREDICTIONS
        # ----------------------------------------------------

        original_text_probability = predict_text(
            text_model,
            original_text,
            original_mask,
        )

        original_multimodal_probability = predict_multimodal(
            multimodal_model,
            audio_embeddings,
            original_text,
            original_mask,
        )

        prediction_rows.append({
            "participant_id": participant_id,
            "actual_label": actual_label,
            "model": "text_only",
            "perturbation": "original",
            "percentage": 0,
            "ad_probability": original_text_probability,
            "predicted_label": int(original_text_probability >= 0.5),
        })

        prediction_rows.append({
            "participant_id": participant_id,
            "actual_label": actual_label,
            "model": "multimodal",
            "perturbation": "original",
            "percentage": 0,
            "ad_probability": original_multimodal_probability,
            "predicted_label": int(
                original_multimodal_probability >= 0.5
            ),
        })

        # ----------------------------------------------------
        # PERTURBATION CONDITIONS
        # ----------------------------------------------------

        for perturbation_type in PERTURBATION_TYPES:

            for percentage in PERTURBATION_LEVELS:

                rng = random.Random(
                    f"{SEED}_{participant_id}_"
                    f"{perturbation_type}_{percentage}"
                )

                perturbed_transcript, _ = perturb_transcript(
                    original_transcript,
                    perturbation_type,
                    percentage,
                    rng,
                )

                text_embeddings, attention_mask = (
                    extract_embeddings(
                        perturbed_transcript,
                        tokenizer,
                        encoder,
                    )
                )

                text_embeddings = add_batch_dimension(
                    text_embeddings, 3
                )

                attention_mask = add_batch_dimension(
                    attention_mask, 2
                )

                # Text-only prediction
                text_probability = predict_text(
                    text_model,
                    text_embeddings,
                    attention_mask,
                )

                # Multimodal prediction; audio stays unchanged
                multimodal_probability = predict_multimodal(
                    multimodal_model,
                    audio_embeddings,
                    text_embeddings,
                    attention_mask,
                )

                prediction_rows.append({
                    "participant_id": participant_id,
                    "actual_label": actual_label,
                    "model": "text_only",
                    "perturbation": perturbation_type,
                    "percentage": percentage,
                    "ad_probability": text_probability,
                    "predicted_label": int(text_probability >= 0.5),
                })

                prediction_rows.append({
                    "participant_id": participant_id,
                    "actual_label": actual_label,
                    "model": "multimodal",
                    "perturbation": perturbation_type,
                    "percentage": percentage,
                    "ad_probability": multimodal_probability,
                    "predicted_label": int(
                        multimodal_probability >= 0.5
                    ),
                })

                print(
                    f"  {perturbation_type} {percentage}% completed"
                )

    # --------------------------------------------------------
    # SAVE PARTICIPANT PREDICTIONS
    # --------------------------------------------------------

    predictions = pd.DataFrame(prediction_rows)

    if len(predictions) != 440:
        raise ValueError(
            f"Expected 440 prediction rows, got {len(predictions)}"
        )

    predictions.to_csv(PREDICTIONS_PATH, index=False)

    print("\nParticipant predictions saved.")

    # --------------------------------------------------------
    # CONDITION-LEVEL METRICS
    # --------------------------------------------------------

    summary_rows = []

    grouped = predictions.groupby(
        ["model", "perturbation", "percentage"],
        sort=False,
    )

    for (model_name, perturbation, percentage), group in grouped:

        metrics = calculate_metrics(group)

        summary_rows.append({
            "model": model_name,
            "perturbation": perturbation,
            "percentage": percentage,
            **metrics,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\nExperiment completed successfully.")
    print("Participants:", len(manifest))
    print("Prediction rows:", len(predictions))
    print("Conditions:", len(summary))
    print("\nSaved files:")
    print(PREDICTIONS_PATH)
    print(SUMMARY_PATH)

    print("\nCondition-level metrics:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
