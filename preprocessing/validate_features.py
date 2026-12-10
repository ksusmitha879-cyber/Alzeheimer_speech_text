
import pandas as pd
from pathlib import Path

FEATURE_DIR = Path("dataset/processed/ADReSS/features")

files = [
    "acoustic_features.csv",
    "reference_linguistic_features.csv",
    "asr_linguistic_features.csv"
]

for filename in files:
    file_path = FEATURE_DIR / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    df = pd.read_csv(file_path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nFirst two rows:")
    print(df.head(2).to_string(index=False))

print("\nFEATURE VALIDATION COMPLETED")
