
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "VAS" / "features"
)

ACOUSTIC_FILE = FEATURE_DIR / "vas_acoustic_features.csv"
LINGUISTIC_FILE = FEATURE_DIR / "vas_linguistic_features.csv"

OUTPUT_FILE = FEATURE_DIR / "vas_combined_features.csv"


def main():

    print("=" * 60)
    print("COMBINING VAS ACOUSTIC AND LINGUISTIC FEATURES")
    print("=" * 60)

    acoustic = pd.read_csv(ACOUSTIC_FILE)
    linguistic = pd.read_csv(LINGUISTIC_FILE)

    # Check for duplicate participant IDs
    if acoustic["participant_id"].duplicated().any():
        raise ValueError("Duplicate IDs in acoustic features.")

    if linguistic["participant_id"].duplicated().any():
        raise ValueError("Duplicate IDs in linguistic features.")

    # Confirm participant matching
    acoustic_ids = set(acoustic["participant_id"])
    linguistic_ids = set(linguistic["participant_id"])

    if acoustic_ids != linguistic_ids:
        raise ValueError("Participant IDs do not match.")

    # Confirm label matching
    labels = acoustic[
        ["participant_id", "label"]
    ].merge(
        linguistic[["participant_id", "label"]],
        on="participant_id",
        suffixes=("_acoustic", "_linguistic")
    )

    if not (
        labels["label_acoustic"] == labels["label_linguistic"]
    ).all():
        raise ValueError("Labels do not match.")

    # Remove repeated metadata before merging
    linguistic_features = linguistic.drop(
        columns=["dataset", "split", "label"]
    )

    # Combine using participant ID
    combined = acoustic.merge(
        linguistic_features,
        on="participant_id",
        how="inner",
        validate="one_to_one"
    )

    # Save combined dataset
    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nCOMBINATION SUMMARY")
    print("Acoustic rows:", len(acoustic))
    print("Linguistic rows:", len(linguistic))
    print("Combined rows:", len(combined))
    print("Combined columns:", len(combined.columns))
    print("Missing values:", combined.isnull().sum().sum())

    print("\nLABEL COUNTS:")
    print(combined["label"].value_counts())

    print("\nOUTPUT FILE:")
    print(OUTPUT_FILE)

    print("\nVAS COMBINED FEATURE CREATION FINISHED")


if __name__ == "__main__":
    main()
