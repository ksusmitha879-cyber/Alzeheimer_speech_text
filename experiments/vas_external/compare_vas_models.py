
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "outputs" / "results" / "vas_external"

FILES = {
    "Audio-only": "vas_audio_only_metrics.csv",
    "Text-only": "vas_text_only_metrics.csv",
    "Multimodal": "vas_multimodal_metrics.csv",
}

required_columns = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1_score",
    "roc_auc",
    "TN",
    "FP",
    "FN",
    "TP",
]

rows = []

for model_name, filename in FILES.items():

    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Missing results file: {file_path}")

    df = pd.read_csv(file_path)

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )

    if len(df) != 1:
        raise ValueError(
            f"Expected one metrics row in {filename}, found {len(df)}"
        )

    row = df.iloc[0]

    if int(row["participants"]) != 65:
        raise ValueError(
            f"Unexpected participant count in {filename}"
        )

    if float(row["threshold"]) != 0.5:
        raise ValueError(
            f"Unexpected threshold in {filename}"
        )

    rows.append({
        "Model": model_name,
        "Participants": int(row["participants"]),
        "Accuracy": row["accuracy"],
        "Precision": row["precision"],
        "Recall": row["recall"],
        "Specificity": row["specificity"],
        "F1-score": row["f1_score"],
        "ROC-AUC": row["roc_auc"],
        "TN": int(row["TN"]),
        "FP": int(row["FP"]),
        "FN": int(row["FN"]),
        "TP": int(row["TP"]),
        "Threshold": row["threshold"],
    })

comparison = pd.DataFrame(rows)

output_path = RESULTS_DIR / "vas_model_comparison.csv"

comparison.to_csv(output_path, index=False)

display_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1-score",
    "ROC-AUC",
]

print("\nVAS EXTERNAL MODEL COMPARISON")
print("Participants: 65")
print("Threshold: 0.5")
print("\n" + comparison.to_string(index=False))

print("\nMETRICS AS PERCENTAGES")
percentage_table = comparison[["Model"] + display_columns].copy()

for column in display_columns:
    percentage_table[column] = (
        percentage_table[column] * 100
    ).round(2)

print(percentage_table.to_string(index=False))

print(f"\nComparison saved to: {output_path}")
