
import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# Paths
MODEL_PATH = Path(
    "outputs/results/interpretable_shap/models/"
    "linguistic_random_forest.joblib"
)

DATA_PATH = Path(
    "dataset/processed/VAS/features/"
    "vas_linguistic_features.csv"
)

OUTPUT_DIR = Path(
    "outputs/results/vas_external_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load existing ADReSS-trained model
model = joblib.load(MODEL_PATH)

# Load VAS linguistic features
df = pd.read_csv(DATA_PATH)

# Keep only healthy and dementia participants
df = df[df["label"].isin(["H", "D"])].copy()

# Target mapping
df["target"] = df["label"].map({"H": 0, "D": 1})

# Use the exact feature order required by the trained model
feature_names = list(model.feature_names_in_)
X = df[feature_names].copy()
y = df["target"]

# Zero-shot prediction: no training or threshold tuning
predictions = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]

# Save participant-level predictions
results = df[
    ["participant_id", "label", "target"]
].copy()

results["predicted_label"] = predictions
results["dementia_probability"] = probabilities

results.to_csv(
    OUTPUT_DIR / "vas_linguistic_predictions.csv",
    index=False
)

# Calculate evaluation metrics
print("\n--- VAS LINGUISTIC ZERO-SHOT EVALUATION ---")
print("Participants:", len(df))
print("Healthy:", (y == 0).sum())
print("Dementia:", (y == 1).sum())

print("\nAccuracy:", accuracy_score(y, predictions))
print(
    "Precision:",
    precision_score(y, predictions, zero_division=0)
)
print(
    "Recall:",
    recall_score(y, predictions, zero_division=0)
)
print(
    "F1-score:",
    f1_score(y, predictions, zero_division=0)
)
print("ROC-AUC:", roc_auc_score(y, probabilities))

print("\nConfusion matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification report:")
print(
    classification_report(
        y,
        predictions,
        target_names=["Healthy", "Dementia"],
        zero_division=0
    )
)

print("\nPredictions saved to:")
print(OUTPUT_DIR / "vas_linguistic_predictions.csv")
