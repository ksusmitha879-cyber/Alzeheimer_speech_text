

from pathlib import Path
import pandas as pd


FILES = {
    "ADReSS acoustic":
        "dataset/processed/ADReSS/features/acoustic_features.csv",

    "ADReSS linguistic":
        "dataset/processed/ADReSS/features/reference_linguistic_features.csv",

    "English Lu acoustic":
        "dataset/processed/English_Lu/features/acoustic_features.csv",

    "English Lu linguistic":
        "dataset/processed/English_Lu/features/linguistic_features.csv",
}


for name, path in FILES.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    df = pd.read_csv(Path(path))

    if name.startswith("ADReSS"):

        print("\nSplit counts:")
        print(df["split"].value_counts(dropna=False))

        print("\nLabel counts by split:")
        print(
            pd.crosstab(
                df["split"],
                df["label"],
                dropna=False
            )
        )

    else:

        print("\nExternal label counts:")
        print(df["label"].value_counts(dropna=False))

    print("\nNumeric feature columns:")

    excluded = {
        "participant_id",
        "dataset",
        "split",
        "label"
    }

    features = [
        column for column in df.columns
        if column not in excluded
    ]

    print(features)
    print("Feature count:", len(features))

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst two rows:")
    print(df.head(2).to_string(index=False))


print("\nINPUT INSPECTION COMPLETE")

