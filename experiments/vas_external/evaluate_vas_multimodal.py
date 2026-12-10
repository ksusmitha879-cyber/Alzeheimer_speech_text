
from pathlib import Path
import sys

import torch
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.cached_multimodal_model import CachedMultimodalClassifier


DEVICE = torch.device("cpu")

MANIFEST_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "manifests"
    / "vas_manifest.csv"
)

AUDIO_CACHE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "VAS"
    / "cached_audio_embeddings"
)

TEXT_CACHE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "VAS"
    / "cached_embeddings"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "best_cached_multimodal_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "results"
    / "vas_external"
)

PREDICTIONS_PATH = (
    OUTPUT_DIR / "vas_multimodal_predictions.csv"
)

METRICS_PATH = (
    OUTPUT_DIR / "vas_multimodal_metrics.csv"
)

THRESHOLD = 0.5


# --------------------------------------------------
# LABEL CONVERSION
# --------------------------------------------------

def convert_label(label):

    label_value = str(label).strip().upper()

    if label_value in ("H", "0"):
        return 0

    elif label_value in ("D", "1"):
        return 1

    else:
        raise ValueError(
            f"Unknown VAS diagnosis label: {label}"
        )


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("Loading VAS manifest...")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "participant_id",
        "dataset",
        "split",
        "label"
    ]

    for column in required_columns:
        if column not in manifest.columns:
            raise ValueError(
                f"Missing manifest column: {column}"
            )

    # Select external VAS participants.

    manifest = manifest[
        (manifest["dataset"] == "VAS")
        & (manifest["split"] == "external")
    ].copy()

    # Exclude MCI.

    manifest["label"] = (
        manifest["label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    manifest = manifest[
        manifest["label"].isin(["H", "D"])
    ].copy()

    if manifest.empty:
        raise ValueError(
            "No VAS external H/D participants found."
        )

    if manifest["participant_id"].duplicated().any():
        raise ValueError(
            "Duplicate participant IDs found in manifest."
        )

    label_counts = manifest["label"].value_counts()

    print("\nSelected VAS participants:", len(manifest))
    print("Label counts:")
    print(label_counts)

    if len(manifest) != 65:
        raise ValueError(
            f"Expected 65 H/D participants, "
            f"found {len(manifest)}"
        )

    if label_counts.get("H", 0) != 36:
        raise ValueError("Expected 36 Healthy participants.")

    if label_counts.get("D", 0) != 29:
        raise ValueError("Expected 29 Dementia participants.")

    # --------------------------------------------------
    # LOAD MODEL CHECKPOINT
    # --------------------------------------------------

    print("\nLoading multimodal checkpoint...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = CachedMultimodalClassifier().to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("Checkpoint loaded successfully.")

    # --------------------------------------------------
    # PREDICTION STORAGE
    # --------------------------------------------------

    actual_labels = []
    predicted_labels = []
    probabilities = []
    participant_ids = []

    print("\nGenerating VAS multimodal predictions...")

    # --------------------------------------------------
    # PARTICIPANT-LEVEL EVALUATION
    # --------------------------------------------------

    with torch.no_grad():

        for _, row in manifest.iterrows():

            participant_id = str(
                row["participant_id"]
            )

            actual = convert_label(row["label"])

            audio_path = (
                AUDIO_CACHE_DIR
                / f"{participant_id}.pt"
            )

            text_path = (
                TEXT_CACHE_DIR
                / f"{participant_id}.pt"
            )

            if not audio_path.exists():
                raise FileNotFoundError(audio_path)

            if not text_path.exists():
                raise FileNotFoundError(text_path)

            # Load audio embeddings.

            audio_data = torch.load(
                audio_path,
                map_location=DEVICE,
                weights_only=True
            )

            # Load text embeddings.

            text_data = torch.load(
                text_path,
                map_location=DEVICE,
                weights_only=True
            )

            # Verify participant IDs.

            if audio_data["participant_id"] != participant_id:
                raise ValueError(
                    f"Audio ID mismatch: {participant_id}"
                )

            if text_data["participant_id"] != participant_id:
                raise ValueError(
                    f"Text ID mismatch: {participant_id}"
                )

            # Verify cached labels.

            audio_label = int(
                audio_data["label"].item()
            )

            text_label = int(
                text_data["label"].item()
            )

            if audio_label != actual:
                raise ValueError(
                    f"Audio label mismatch: {participant_id}"
                )

            if text_label != actual:
                raise ValueError(
                    f"Text label mismatch: {participant_id}"
                )

            # Prepare model inputs.

            audio = (
                audio_data["audio_embeddings"]
                .unsqueeze(0)
                .to(DEVICE)
            )

            text = (
                text_data["text_embeddings"]
                .unsqueeze(0)
                .to(DEVICE)
            )

            mask = (
                text_data["attention_mask"]
                .unsqueeze(0)
                .to(DEVICE)
            )

            # Validate input dimensions.

            if audio.ndim != 3 or audio.shape[-1] != 768:
                raise ValueError(
                    f"Unexpected audio shape for "
                    f"{participant_id}: {audio.shape}"
                )

            if text.shape != (1, 512, 768):
                raise ValueError(
                    f"Unexpected text shape for "
                    f"{participant_id}: {text.shape}"
                )

            if mask.shape != (1, 512):
                raise ValueError(
                    f"Unexpected attention mask shape for "
                    f"{participant_id}: {mask.shape}"
                )

            # Multimodal prediction.

            logits, audio_weights, text_weights = model(
                audio,
                text,
                mask
            )

            probability = torch.sigmoid(
                logits
            ).item()

            prediction = (
                1 if probability >= THRESHOLD else 0
            )

            # Store results.

            participant_ids.append(participant_id)
            actual_labels.append(actual)
            predicted_labels.append(prediction)
            probabilities.append(probability)

            print(
                participant_id,
                "| Actual:", actual,
                "| Predicted:", prediction,
                "| Dementia probability:",
                round(probability, 4)
            )

    # --------------------------------------------------
    # CALCULATE EVALUATION METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    precision = precision_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    if len(set(actual_labels)) == 2:

        auc = roc_auc_score(
            actual_labels,
            probabilities
        )

    else:
        auc = float("nan")

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n====================================")
    print("FINAL VAS MULTIMODAL RESULTS")
    print("====================================")

    print("Participants:", len(actual_labels))
    print("Threshold:", THRESHOLD)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Specificity:", round(specificity, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nCONFUSION MATRIX")

    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1],
            target_names=["Healthy", "Dementia"],
            zero_division=0
        )
    )

    # --------------------------------------------------
    # SAVE PARTICIPANT PREDICTIONS
    # --------------------------------------------------

    results = pd.DataFrame({

        "participant_id": participant_ids,

        "actual_label": actual_labels,

        "predicted_label": predicted_labels,

        "Dementia_probability": probabilities

    })

    results["actual_label"] = (
        results["actual_label"]
        .map({0: "Healthy", 1: "Dementia"})
    )

    results["predicted_label"] = (
        results["predicted_label"]
        .map({0: "Healthy", 1: "Dementia"})
    )

    # --------------------------------------------------
    # SAVE SUMMARY METRICS
    # --------------------------------------------------

    metrics = pd.DataFrame([{

        "dataset": "VAS",

        "model": "Multimodal",

        "participants": len(actual_labels),

        "healthy_participants": tn + fp,

        "dementia_participants": tp + fn,

        "threshold": THRESHOLD,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "specificity": specificity,

        "f1_score": f1,

        "roc_auc": auc,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp

    }])

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False
    )

    print("\nSaved participant predictions:")
    print(PREDICTIONS_PATH)

    print("\nSaved evaluation metrics:")
    print(METRICS_PATH)

    print("\nVAS multimodal external evaluation completed.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
