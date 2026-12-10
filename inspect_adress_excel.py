
from pathlib import Path
import pandas as pd

files = [
    Path.home() / "Downloads" / "2020Participants.xlsx",
    Path.home() / "Downloads" / "2020Results.xlsx"
]

for file in files:
    print("\n" + "=" * 60)
    print("FILE:", file.name)

    if not file.exists():
        print("File not found:", file)
        continue

    excel = pd.ExcelFile(file)
    print("Sheets:", excel.sheet_names)

    for sheet in excel.sheet_names:
        df = pd.read_excel(file, sheet_name=sheet)

        print("\nSheet:", sheet)
        print("Rows and columns:", df.shape)
        print("Column names:", df.columns.tolist())

        # Show only potentially relevant label columns
        for col in df.columns:
            if any(word in str(col).lower()
                   for word in ["label", "diagnosis", "group",
                                "class", "condition", "category"]):
                print("\nPossible label column:", col)
                print(df[col].value_counts(dropna=False).head(20))
