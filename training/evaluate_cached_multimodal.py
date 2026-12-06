
import torch
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from training.cached_data import create_cached_dataloader
from models.cached_multimodal_model import CachedMultimodalClassifier


DEVICE = torch.device("cpu")

VALIDATION_CSV = "dataset/manifests/adress_validation.csv"

CHECKPOINT_PATH = (
    "outputs/checkpoints/best_cached_multimodal_model.pth"
)

OUTPUT_PATH = (
    "outputs/results/internal/"
    "cached_multimodal_validation_predictions.csv"
)


def main():

    print("Loading validation data...")

    loader = create_cached_dataloader(
        VALIDATION_CSV,
        batch_size=1,
        shuffle=False
    )

    print("Validation participants:", len(loader.dataset))

    print("\nLoading best model checkpoint...")

    model = CachedMultimodalClassifier().to(DEVICE)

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

    print("\nGenerating predictions...")

    with torch.no_grad():

        for batch in loader:

            participant_id = batch["participant_id"][0]

            audio = batch["audio_embeddings"].to(DEVICE)
            text = batch["text_embeddings"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)

            logits, audio_weights, text_weights = model(
                audio,
                text,
                mask
            )

            probability = torch.sigmoid(logits).item()

            prediction = 1 if probability >= 0.5 else 0

            actual = int(batch["label"].item())

            participant_ids.append(participant_id)
            actual_labels.append(actual)
            predicted_labels.append(prediction)
            probabilities.append(probability)

            print(
                participant_id,
                "| Actual:", actual,
                "| Predicted:", prediction,
                "| AD probability:", round(probability, 4)
            )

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

    specificity = tn / (tn + fp) if (tn + fp) else 0

    print("\nFINAL VALIDATION RESULTS")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Specificity:", round(specificity, 4))
    print("F1-score:", round(f1, 4))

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
            target_names=["HC", "AD"],
            zero_division=0
        )
    )

    results = pd.DataFrame({
        "participant_id": participant_ids,
        "actual_label": actual_labels,
        "predicted_label": predicted_labels,
        "AD_probability": probabilities
    })

    results["actual_label"] = results["actual_label"].map({
        0: "HC",
        1: "AD"
    })

    results["predicted_label"] = results["predicted_label"].map({
        0: "HC",
        1: "AD"
    })

    output_path = __import__("pathlib").Path(OUTPUT_PATH)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_path, index=False)

    print("\nPredictions saved to:", output_path)


if __name__ == "__main__":
    main()
