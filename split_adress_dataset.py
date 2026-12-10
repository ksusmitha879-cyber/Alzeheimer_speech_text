
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "dataset" / "manifests" / "adress_manifest.csv"
OUTPUT = ROOT / "dataset" / "manifests"

df = pd.read_csv(MANIFEST)

# Keep official test participants separate
train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

# Create participant-level stratified split
train_participants, val_participants = train_test_split(
    train_df,
    test_size=0.20,
    random_state=42,
    stratify=train_df["label"]
)

# Save all three manifests
train_participants.to_csv(
    OUTPUT / "adress_train.csv", index=False
)

val_participants.to_csv(
    OUTPUT / "adress_validation.csv", index=False
)

test_df.to_csv(
    OUTPUT / "adress_test.csv", index=False
)

print("\nTRAINING COUNTS")
print(train_participants["label"].value_counts())

print("\nVALIDATION COUNTS")
print(val_participants["label"].value_counts())

print("\nOFFICIAL TEST PARTICIPANTS:", len(test_df))

print("\nTOTAL PARTICIPANTS:",
      len(train_participants) +
      len(val_participants) +
      len(test_df))

print("\nAll three manifests saved successfully.")
