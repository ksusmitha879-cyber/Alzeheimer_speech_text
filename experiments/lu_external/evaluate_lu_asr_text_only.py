import torch
import pandas as pd

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)

from models.cached_text_only_model import CachedTextOnlyClassifier

DEVICE = torch.device("cpu")

MANIFEST_PATH = PROJECT_ROOT / "dataset/manifests/lu_manifest.csv"

CACHE_DIR = (
    PROJECT_ROOT / "dataset/processed/English_Lu/cached_embeddings_asr"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs/checkpoints/best_cached_text_asr_model.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs/results/external_asr"

PREDICTIONS_PATH = OUTPUT_DIR / "lu_asr_text_only_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "lu_asr_text_only_metrics.csv"

LABEL_MAP = {"HC": 0, "AD": 1}


def main():

    print("Loading English Lu external manifest...")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not CACHE_DIR.exists():
        raise FileNotFoundError(CACHE_DIR)

    if PREDICTIONS_PATH.exists() or METRICS_PATH.exists():
        raise FileExistsError(
            "ASR evaluation output already exists. "
            "Stopping to prevent overwriting."
        )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"participant_id": str}
    )

    required_columns = {
        "participant_id", "dataset", "split", "label"
    }

    if not required_columns.issubset(manifest.columns):
        raise ValueError(
            f"Missing manifest columns: "
            f"{required_columns - set(manifest.columns)}"
        )

    manifest = manifest[
        (manifest["dataset"] == "English_Lu") &
        (manifest["split"] == "external")
    ].copy()

    if len(manifest) != 42:
        raise ValueError(
            f"Expected 42 external participants, found {len(manifest)}"
        )

    if manifest["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant IDs in manifest.")

    if not set(manifest["label"].unique()).issubset(LABEL_MAP):
        raise ValueError("Unexpected labels in manifest.")

    print("External participants:", len(manifest))
    print("Manifest label counts:")
    print(manifest["label"].value_counts())

    print("\nLoading ASR text-only checkpoint...")

    model = CachedTextOnlyClassifier().to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    actual_labels = []
    predicted_labels = []
    probabilities = []
    participant_ids = []

    print("\nGenerating English Lu ASR text-only predictions...")

    with torch.no_grad():

        for _, row in manifest.iterrows():

            participant_id = str(row["participant_id"])
            manifest_label = LABEL_MAP[row["label"]]

            embedding_path = CACHE_DIR / f"{participant_id}.pt"

            if not embedding_path.exists():
                raise FileNotFoundError(
                    f"Missing ASR embedding: {embedding_path}"
                )

            data = torch.load(
                embedding_path,
                map_location=DEVICE,
                weights_only=True
            )

            if str(data["participant_id"]) != participant_id:
                raise ValueError(
                    f"Participant ID mismatch: {participant_id}"
                )

            cached_label = int(data["label"].item())

            if cached_label != manifest_label:
                raise ValueError(
                    f"Label mismatch for {participant_id}: "
                    f"manifest={manifest_label}, cache={cached_label}"
                )

            text = data["text_embeddings"].unsqueeze(0).to(DEVICE)
            mask = data["attention_mask"].unsqueeze(0).to(DEVICE)

            if text.shape != (1, 512, 768):
                raise ValueError(
                    f"Unexpected text shape for {participant_id}: "
                    f"{tuple(text.shape)}"
                )

            if mask.shape != (1, 512):
                raise ValueError(
                    f"Unexpected mask shape for {participant_id}: "
                    f"{tuple(mask.shape)}"
                )

            logits = model(text, mask)
            probability = torch.sigmoid(logits).item()

            prediction = 1 if probability >= 0.5 else 0

            participant_ids.append(participant_id)
            actual_labels.append(manifest_label)
            predicted_labels.append(prediction)
            probabilities.append(probability)

            print(
                participant_id,
                "| Actual:", manifest_label,
                "| Predicted:", prediction,
                "| AD probability:", round(probability, 4)
            )

    print("\nCalculating ASR external evaluation metrics...")

    accuracy = accuracy_score(actual_labels, predicted_labels)

    precision = precision_score(
        actual_labels, predicted_labels, zero_division=0
    )

    recall = recall_score(
        actual_labels, predicted_labels, zero_division=0
    )

    f1 = f1_score(
        actual_labels, predicted_labels, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    auc = (
        roc_auc_score(actual_labels, probabilities)
        if len(set(actual_labels)) == 2
        else float("nan")
    )

    print("\nENGLISH LU ASR TEXT-ONLY RESULTS")
    print("Participants:", len(actual_labels))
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

    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["HC", "AD"],
        zero_division=0
    ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({
        "participant_id": participant_ids,
        "actual_label": actual_labels,
        "predicted_label": predicted_labels,
        "AD_probability": probabilities
    })

    predictions["actual_label"] = predictions["actual_label"].map(
        {0: "HC", 1: "AD"}
    )

    predictions["predicted_label"] = predictions["predicted_label"].map(
        {0: "HC", 1: "AD"}
    )

    predictions.to_csv(PREDICTIONS_PATH, index=False)

    metrics = pd.DataFrame([{
        "dataset": "English_Lu",
        "model": "ASR Text-only",
        "transcript_type": "Whisper-generated",
        "participants": len(actual_labels),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "threshold": 0.5
    }])

    metrics.to_csv(METRICS_PATH, index=False)

    print("\nPredictions saved to:", PREDICTIONS_PATH)
    print("Metrics saved to:", METRICS_PATH)
    print("\nEnglish Lu ASR text-only evaluation completed.")


if __name__ == "__main__":
    main()
