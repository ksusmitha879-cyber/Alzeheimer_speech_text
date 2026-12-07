
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "results" / "final_consolidated"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Stop rather than overwrite any previously generated final files.
output_files = [
    "classification_comparison.csv",
    "transcript_robustness.csv",
    "shap_stability.csv",
    "attention_stability.csv",
]

existing = [name for name in output_files if (OUTPUT / name).exists()]
if existing:
    raise FileExistsError(
        f"These output files already exist. Nothing was overwritten: {existing}"
    )


def read_csv(relative_path):
    path = ROOT / relative_path

    if not path.exists():
        raise FileNotFoundError(f"Required source file not found: {path}")

    return pd.read_csv(path)


# 1. ADReSS internal results
adress = read_csv(
    "outputs/results/internal/all_model_comparison.csv"
)

adress = adress.rename(columns={
    "Model": "model",
    "Participants": "participants",
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "Specificity": "specificity",
    "F1-score": "f1_score",
})

adress["dataset"] = "ADReSS"
adress["evaluation"] = "Internal"

# 2. English Lu external results
lu_files = [
    "outputs/results/external/lu_audio_only_metrics.csv",
    "outputs/results/external/lu_text_only_metrics.csv",
    "outputs/results/external/lu_multimodal_metrics.csv",
]

lu = pd.concat(
    [read_csv(filename) for filename in lu_files],
    ignore_index=True
)

lu["evaluation"] = "External"

# 3. VAS external results
vas = read_csv(
    "outputs/results/vas_external/vas_model_comparison.csv"
)

vas = vas.rename(columns={
    "Model": "model",
    "Participants": "participants",
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "Specificity": "specificity",
    "F1-score": "f1_score",
    "ROC-AUC": "roc_auc",
    "Threshold": "threshold",
})

vas["dataset"] = "VAS"
vas["evaluation"] = "External exploratory"

# Standardize model names for the final table.
model_names = {
    "Reference Audio-only (Whisper)": "Audio-only",
    "Reference Text-only (BERT)": "Text-only",
    "Reference Multimodal": "Multimodal",
    "ASR Text-only (Whisper + BERT)": "ASR Text-only",
    "ASR Multimodal (Whisper + BERT)": "ASR Multimodal",
}

adress["model"] = adress["model"].replace(model_names)

classification = pd.concat(
    [adress, lu, vas],
    ignore_index=True,
    sort=False
)

classification_columns = [
    "dataset", "evaluation", "model", "participants",
    "accuracy", "precision", "recall", "specificity",
    "f1_score", "roc_auc", "threshold",
    "TN", "FP", "FN", "TP"
]

classification = classification.reindex(
    columns=classification_columns
)

# 4. Transcript robustness
robustness = read_csv(
    "outputs/results/robustness/transcript_prediction_robustness/robustness_metrics.csv"
)

# 5. Global SHAP stability
shap = read_csv(
    "outputs/results/interpretable_shap/global_explanation_stability.csv"
)

# 6. Attention stability
attention = read_csv(
    "outputs/results/explainability/attention_stability_perturbation/attention_stability_summary.csv"
)

# Save all outputs under the new folder only.
tables = {
    "classification_comparison.csv": classification,
    "transcript_robustness.csv": robustness,
    "shap_stability.csv": shap,
    "attention_stability.csv": attention,
}

for filename, dataframe in tables.items():
    dataframe.to_csv(OUTPUT / filename, index=False)
    print(f"Created: {filename} | Rows: {len(dataframe)}")

print("\nFinal results consolidation completed.")
print("Output folder:", OUTPUT)
