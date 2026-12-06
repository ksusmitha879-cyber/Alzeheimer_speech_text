
import pandas as pd
from pathlib import Path


FILES = {
    "ADReSS acoustic":
        "dataset/processed/ADReSS/features/acoustic_features.csv",

    "Lu acoustic":
        "dataset/processed/English_Lu/features/acoustic_features.csv",

    "ADReSS reference linguistic":
        "dataset/processed/ADReSS/features/reference_linguistic_features.csv",

    "Lu linguistic":
        "dataset/processed/English_Lu/features/linguistic_features.csv",
}


data = {}


for name, path in FILES.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    file_path = Path(path)

    if not file_path.exists():

        print("FILE MISSING:", path)
        continue

    df = pd.read_csv(file_path)

    data[name] = df

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("Column names:")
    print(df.columns.tolist())

    if "participant_id" in df.columns:

        print(
            "Duplicate IDs:",
            df["participant_id"].duplicated().sum()
        )

    if "label" in df.columns:

        print(
            "Labels:",
            df["label"].value_counts(dropna=False).to_dict()
        )

    print(
        "Missing values:",
        int(df.isna().sum().sum())
    )


print("\n" + "=" * 60)
print("COMMON FEATURE COLUMNS")
print("=" * 60)

if "ADReSS acoustic" in data and "Lu acoustic" in data:

    common = (
        set(data["ADReSS acoustic"].columns)
        & set(data["Lu acoustic"].columns)
    )

    print("\nCommon acoustic columns:")
    print(sorted(common))


if (
    "ADReSS reference linguistic" in data
    and "Lu linguistic" in data
):

    common = (
        set(data["ADReSS reference linguistic"].columns)
        & set(data["Lu linguistic"].columns)
    )

    print("\nCommon linguistic columns:")
    print(sorted(common))
print("\n" + "=" * 60)
print("FINAL FEATURE ALIGNMENT")
print("=" * 60)

pairs = [
    ("ADReSS acoustic", "Lu acoustic"),
    ("ADReSS reference linguistic", "Lu linguistic")
]

metadata = {
    "participant_id",
    "dataset",
    "split",
    "label"
}

for first, second in pairs:

    if first not in data or second not in data:
        continue

    first_features = set(data[first].columns) - metadata
    second_features = set(data[second].columns) - metadata

    print(f"\n{first} vs {second}")
    print("ADReSS-only features:", sorted(first_features - second_features))
    print("Lu-only features:", sorted(second_features - first_features))
    print("Common features:", len(first_features & second_features))