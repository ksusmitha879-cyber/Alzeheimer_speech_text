
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


RESULTS_DIR = Path("outputs/results/internal")

MODEL_FILES = {
    "Reference Audio-only (Whisper)": "cached_audio_validation_predictions.csv",
    "Reference Text-only (BERT)": "cached_text_validation_predictions.csv",
    "Reference Multimodal": "cached_multimodal_validation_predictions.csv",
    "ASR Text-only (Whisper + BERT)": "cached_text_asr_validation_predictions.csv",
    "ASR Multimodal (Whisper + BERT)": "cached_multimodal_asr_validation_predictions.csv"
}

def normalize_labels(series, filename, column_name):

    values = series.astype(str).str.strip().str.upper()

    label_mapping = {
        "0": "HC",
        "1": "AD",
        "HC": "HC",
        "AD": "AD"
    }

    unexpected = set(values) - set(label_mapping)

    if unexpected:
        raise ValueError(
            f"Unexpected {column_name} labels in {filename}: {unexpected}"
        )

    return values.map(label_mapping)
def evaluate_model(model_name, filename):

    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {file_path}"
        )

    data = pd.read_csv(file_path)

    required_columns = {
        "participant_id",
        "actual_label",
        "predicted_label"
    }

    if not required_columns.issubset(data.columns):
        raise ValueError(
            f"Required columns missing in {filename}"
        )

    if data["participant_id"].duplicated().any():
        raise ValueError(
            f"Duplicate participant IDs in {filename}"
        )





    actual = normalize_labels(
        data["actual_label"], filename, "actual"
    )

    predicted = normalize_labels(
        data["predicted_label"], filename, "predicted"
    )
    

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=["HC", "AD"]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    metrics = {
        "Model": model_name,
        "Participants": len(data),
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, pos_label="AD", zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, pos_label="AD", zero_division=0
        ),
        "Specificity": specificity,
        "F1-score": f1_score(
            actual, predicted, pos_label="AD", zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    labels_by_participant = dict(
        zip(
            data["participant_id"].astype(str),
            actual
        )
    )

    return metrics, labels_by_participant


def main():

    print("COMPARING REFERENCE AND ASR MODELS")
    print("=" * 60)

    results = []
    participant_labels = []

    for model_name, filename in MODEL_FILES.items():

        print(f"\nEvaluating: {model_name}")

        metrics, labels = evaluate_model(
            model_name,
            filename
        )

        results.append(metrics)
        participant_labels.append(labels)

        print("Participants:", metrics["Participants"])
        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("F1-score:", round(metrics["F1-score"], 4))

    reference_labels = participant_labels[0]

    for labels in participant_labels[1:]:

        if labels != reference_labels:
            raise ValueError(
                "Validation participants or actual labels do not match."
            )

    comparison = pd.DataFrame(results)

    print("\n\nFINAL MODEL COMPARISON")
    print("=" * 85)

    print(
        comparison.to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "Specificity": "{:.4f}".format,
                "F1-score": "{:.4f}".format
            }
        )
    )

    output_file = RESULTS_DIR / "all_model_comparison.csv"

    comparison.to_csv(output_file, index=False)

    print("\nComparison saved to:", output_file)

    print("\nAll five configurations use identical validation participants.")
    print("Actual participant labels were also verified.")
    print("No models were retrained or modified.")
    print("Original baseline_comparison.csv remains untouched.")


if __name__ == "__main__":
    main()
