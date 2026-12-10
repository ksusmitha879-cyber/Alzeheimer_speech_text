
import pandas as pd
from pathlib import Path


FILES = [
    "dataset/manifests/adress_train.csv",
    "dataset/manifests/adress_validation.csv",
    "dataset/manifests/adress_test.csv"
]


for filename in FILES:

    path = Path(filename)

    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    if not path.exists():

        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nFirst three rows:")
    print(df.head(3).to_string(index=False))

    if "label" in df.columns:

        print("\nLabel counts:")
        print(df["label"].value_counts(dropna=False))

print("\nMANIFEST INSPECTION COMPLETE")
