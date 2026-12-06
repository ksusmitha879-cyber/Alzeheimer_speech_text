
import torch
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from training.cached_asr_data import create_asr_dataloader
from models.cached_multimodal_model import CachedMultimodalClassifier


DEVICE = torch.device("cpu")

VALIDATION_CSV = "dataset/manifests/adress_validation.csv"

CHECKPOINT_PATH = (
    "outputs/checkpoints/best_cached_multimodal_asr_model.pth"
)

OUTPUT_PATH = (
    "outputs/results/internal/cached_multimodal_asr_validation_predictions.csv"
)


def main():

    print("Loading ASR multimodal validation data...")

    loader = create_asr_dataloader(
        VALIDATION_CSV,
        batch_size=1,
        shuffle=False
    )

    print("Validation participants:", len(loader.dataset))

    model = CachedMultimodalClassifier().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    actual_labels = []
    predicted_labels = []
    probabilities = []
    participant_ids = []

    print("\nGenerating ASR multimodal predictions...")

    with torch.no_grad():

        for batch in loader:

            participant_id = batch["participant_id"][0]

            audio = batch["audio_embeddings"].to(DEVICE)
            text = batch["text_embeddings"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)

            label = batch["label"].item()

            logits, _, _ = model(audio, text, mask)

            probability = torch.sigmoid(logits).item()
            prediction = int(probability >= 0.5)

            participant_ids.append(participant_id)
            actual_labels.append(int(label))
            predicted_labels.append(prediction)
            probabilities.append(probability)

            print(
                f"{participant_id} | "
                f"Actual: {int(label)} | "
                f"Predicted: {prediction} | "
                f"AD probability: {probability:.4f}"
            )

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

    print("\n" + "=" * 55)
    print("ASR MULTIMODAL VALIDATION RESULTS")
    print("=" * 55)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Specificity:", round(specificity, 4))
    print("F1-score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    ))

    print("\nClassification Report:")
    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["HC", "AD"],
        zero_division=0
    ))

    results = pd.DataFrame({
        "participant_id": participant_ids,
        "actual_label": actual_labels,
        "predicted_label": predicted_labels,
        "ad_probability": probabilities
    })

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    print("\nPredictions saved to:", output_path)


if __name__ == "__main__":
    main()
