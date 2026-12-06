
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "outputs" / "results" / "interpretable_shap"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = OUTPUT_DIR / "models"
SHAP_DIR = OUTPUT_DIR / "shap_values"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR.mkdir(exist_ok=True)
SHAP_DIR.mkdir(exist_ok=True)
PREDICTION_DIR.mkdir(exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "adress_acoustic":
        ROOT / "dataset/processed/ADReSS/features/acoustic_features.csv",

    "adress_linguistic":
        ROOT / "dataset/processed/ADReSS/features/reference_linguistic_features.csv",

    "lu_acoustic":
        ROOT / "dataset/processed/English_Lu/features/acoustic_features.csv",

    "lu_linguistic":
        ROOT / "dataset/processed/English_Lu/features/linguistic_features.csv",

    "train_manifest":
        ROOT / "dataset/manifests/adress_train.csv",

    "validation_manifest":
        ROOT / "dataset/manifests/adress_validation.csv",

    "lu_manifest":
        ROOT / "dataset/manifests/lu_manifest.csv",
}


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

METADATA_COLUMNS = {
    "participant_id",
    "dataset",
    "split",
    "label"
}

MODEL_FEATURES = {}


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading feature tables...")

adress_acoustic = pd.read_csv(FILES["adress_acoustic"])
adress_linguistic = pd.read_csv(FILES["adress_linguistic"])

lu_acoustic = pd.read_csv(FILES["lu_acoustic"])
lu_linguistic = pd.read_csv(FILES["lu_linguistic"])

train_manifest = pd.read_csv(FILES["train_manifest"])
validation_manifest = pd.read_csv(FILES["validation_manifest"])
lu_manifest = pd.read_csv(FILES["lu_manifest"])


# ============================================================
# PARTICIPANT ID FILTERING
# ============================================================

train_ids = set(train_manifest["participant_id"].astype(str))
validation_ids = set(validation_manifest["participant_id"].astype(str))
lu_ids = set(lu_manifest["participant_id"].astype(str))


def filter_by_ids(df, participant_ids):

    result = df[
        df["participant_id"].astype(str).isin(participant_ids)
    ].copy()

    result["participant_id"] = result["participant_id"].astype(str)

    return result


adress_acoustic_train = filter_by_ids(adress_acoustic, train_ids)
adress_linguistic_train = filter_by_ids(adress_linguistic, train_ids)

adress_acoustic_val = filter_by_ids(adress_acoustic, validation_ids)
adress_linguistic_val = filter_by_ids(adress_linguistic, validation_ids)

lu_acoustic = filter_by_ids(lu_acoustic, lu_ids)
lu_linguistic = filter_by_ids(lu_linguistic, lu_ids)


# ============================================================
# LABEL CONVERSION
# ============================================================

def convert_labels(series):

    mapping = {
        "HC": 0,
        "AD": 1
    }

    labels = series.map(mapping)

    if labels.isna().any():
        raise ValueError("Unknown or missing class labels detected.")

    return labels.astype(int)



# ============================================================
# MERGE FEATURE TABLES
# ============================================================

def merge_features(acoustic_df, linguistic_df):

    # Select acoustic features
    acoustic_features = [
        col for col in acoustic_df.columns
        if col not in METADATA_COLUMNS
    ]

    # Select linguistic features
    # Exclude word_count because it already exists
    # in the acoustic feature table.
    linguistic_features = [
        col for col in linguistic_df.columns
        if col not in METADATA_COLUMNS
        and col != "word_count"
    ]

    # Merge using participant ID
    merged = pd.merge(
        acoustic_df[
            ["participant_id"] + acoustic_features + ["label"]
        ],
        linguistic_df[
            ["participant_id"] + linguistic_features + ["label"]
        ],
        on="participant_id",
        suffixes=("_acoustic", "_linguistic"),
        validate="one_to_one"
    )

    # Verify that both feature tables have matching labels
    if not (
        merged["label_acoustic"].values
        == merged["label_linguistic"].values
    ).all():
        raise ValueError(
            "Labels do not match between acoustic and linguistic tables."
        )

    # Keep one label column
    merged["label"] = merged["label_acoustic"]

    merged.drop(
        columns=["label_acoustic", "label_linguistic"],
        inplace=True
    )

    return merged


# ============================================================
# PREPARE THREE MODEL DATASETS
# ============================================================






def get_features(df):

    return [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]


# Acoustic-only datasets
train_acoustic = adress_acoustic_train.copy()
val_acoustic = adress_acoustic_val.copy()
lu_acoustic = lu_acoustic.copy()


# Linguistic-only datasets
train_linguistic = adress_linguistic_train.copy()
val_linguistic = adress_linguistic_val.copy()
lu_linguistic = lu_linguistic.copy()


# Combined datasets
train_combined = merge_features(
    adress_acoustic_train,
    adress_linguistic_train
)

val_combined = merge_features(
    adress_acoustic_val,
    adress_linguistic_val
)

lu_combined = merge_features(
    lu_acoustic,
    lu_linguistic
)


# Feature names
acoustic_features = get_features(train_acoustic)

linguistic_features = get_features(train_linguistic)

combined_features = get_features(train_combined)


print("\nPrepared model datasets:")
print("Acoustic features:", len(acoustic_features))
print("Linguistic features:", len(linguistic_features))
print("Combined features:", len(combined_features))


# ============================================================
# FEATURE TABLES FOR EACH MODEL
# ============================================================

MODEL_CONFIGS = {
    "acoustic": (
        train_acoustic,
        val_acoustic,
        lu_acoustic,
        acoustic_features
    ),

    "linguistic": (
        train_linguistic,
        val_linguistic,
        lu_linguistic,
        linguistic_features
    ),

    "combined": (
        train_combined,
        val_combined,
        lu_combined,
        combined_features
    )
}


# ============================================================
# VALIDATION CHECKS
# ============================================================

print("\nChecking participant counts...")

assert len(train_ids) == 86
assert len(validation_ids) == 22
assert len(lu_ids) == 42

assert train_ids.isdisjoint(validation_ids)
# Expected feature counts
assert len(acoustic_features) == 14
assert len(linguistic_features) == 14
assert len(combined_features) == 27

# Verify feature columns match across datasets
for name, (train_df, val_df, external_df, features) in MODEL_CONFIGS.items():

    for df in [val_df, external_df]:
        assert set(features).issubset(df.columns), (
            f"Feature mismatch in {name}"
        )

    # Verify participant IDs are unique
    assert train_df["participant_id"].is_unique, name
    assert val_df["participant_id"].is_unique, name
    assert external_df["participant_id"].is_unique, name

    # Verify no missing feature values
    assert not train_df[features].isna().any().any(), name
    assert not val_df[features].isna().any().any(), name
    assert not external_df[features].isna().any().any(), name

print("All feature and participant checks passed.")

for name, (train_df, val_df, external_df, features) in MODEL_CONFIGS.items():

    assert len(train_df) == 86, name
    assert len(val_df) == 22, name
    assert len(external_df) == 42, name

    assert not train_df[features].isna().any().any(), name
    assert not val_df[features].isna().any().any(), name
    assert not external_df[features].isna().any().any(), name

    print(
        name,
        "| features:", len(features),
        "| train:", len(train_df),
        "| validation:", len(val_df),
        "| external:", len(external_df)
    )


# ============================================================
# MODEL TRAINING AND SHAP
# ============================================================

all_metrics = []

for model_name, (
    train_df,
    val_df,
    external_df,
    features
) in MODEL_CONFIGS.items():

    print("\n" + "=" * 65)
    print("TRAINING:", model_name.upper())
    print("=" * 65)

    X_train = train_df[features].astype(float)
    X_val = val_df[features].astype(float)
    X_external = external_df[features].astype(float)

    y_train = convert_labels(train_df["label"])
    y_val = convert_labels(val_df["label"])
    y_external = convert_labels(external_df["label"])

    # --------------------------------------------------------
    # TRAIN RANDOM FOREST
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    model_path = MODEL_DIR / f"{model_name}_random_forest.joblib"

    joblib.dump(model, model_path)

    print("Model saved:", model_path)

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    evaluation_sets = {
        "validation": (X_val, y_val, val_df),
        "external_lu": (X_external, y_external, external_df)
    }

    for split_name, (X, y, source_df) in evaluation_sets.items():

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        ).ravel()

        specificity = tn / (tn + fp) if (tn + fp) else 0.0

        try:
            auc = roc_auc_score(y, probabilities)
        except ValueError:
            auc = np.nan

        metrics = {
            "model": model_name,
            "dataset": split_name,
            "participants": len(y),
            "accuracy": accuracy_score(y, predictions),
            "precision": precision_score(y, predictions, zero_division=0),
            "recall": recall_score(y, predictions, zero_division=0),
            "specificity": specificity,
            "f1": f1_score(y, predictions, zero_division=0),
            "roc_auc": auc,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }

        all_metrics.append(metrics)

        prediction_output = pd.DataFrame({
            "participant_id": source_df["participant_id"].values,
            "true_label": y.values,
            "predicted_label": predictions,
            "probability_AD": probabilities
        })

        prediction_output.to_csv(
            PREDICTION_DIR / f"{model_name}_{split_name}_predictions.csv",
            index=False
        )

        print("\n", split_name)
        print(json.dumps(metrics, indent=4))

    # --------------------------------------------------------
    # SHAP TREE EXPLAINER
    # --------------------------------------------------------

    print("\nCalculating SHAP values...")

    explainer = shap.TreeExplainer(model)

    explanation_sets = {
        "validation": X_val,
        "external_lu": X_external
    }

    for split_name, X in explanation_sets.items():

        shap_values = explainer.shap_values(X)

        # SHAP versions may return either a list of arrays
        # or an array with class dimension.
        if isinstance(shap_values, list):
            values = shap_values[1]
        else:
            values = np.asarray(shap_values)

            if values.ndim == 3:
                if values.shape[-1] == 2:
                    values = values[:, :, 1]
                elif values.shape[0] == 2:
                    values = values[1]

        values = np.asarray(values)

        if values.shape != X.shape:
            raise ValueError(
                f"Unexpected SHAP shape for {model_name}/{split_name}: "
                f"{values.shape}, expected {X.shape}"
            )

        shap_df = pd.DataFrame(
            values,
            columns=features
        )

        shap_df.insert(
            0,
            "participant_id",
            (
                val_df["participant_id"].values
                if split_name == "validation"
                else external_df["participant_id"].values
            )
        )

        shap_df.to_csv(
            SHAP_DIR / f"{model_name}_{split_name}_shap_values.csv",
            index=False
        )

        importance = pd.DataFrame({
            "feature": features,
            "mean_absolute_shap": np.abs(values).mean(axis=0)
        }).sort_values(
            "mean_absolute_shap",
            ascending=False
        )

        importance.to_csv(
            SHAP_DIR / f"{model_name}_{split_name}_shap_importance.csv",
            index=False
        )

        print(
            f"Saved SHAP values and importance: "
            f"{model_name}/{split_name}"
        )


# ============================================================
# SAVE FINAL METRICS
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

metrics_path = OUTPUT_DIR / "model_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

print("\n" + "=" * 65)
print("INTERPRETABLE SHAP EXPERIMENT COMPLETE")
print("=" * 65)

print("\nFinal metrics:")
print(metrics_df.to_string(index=False))

print("\nMetrics saved:", metrics_path)
print("\nOutput directory:", OUTPUT_DIR)
