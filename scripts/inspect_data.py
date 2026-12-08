import csv
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

files = sorted(RAW_DIR.glob("*.tsv"))

print(f"Found {len(files)} dataset files.\n")

for file in files:
    print("=" * 60)
    print("FILE:", file.name)

    df = pd.read_csv(
        file,
        sep="\t",
        nrows=2000,
        dtype=str,
        keep_default_na=False,
        engine="python",
        quoting=csv.QUOTE_NONE
    )

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nSample rows loaded:", len(df))

    print("\nError categories:")
    print(df["category"].value_counts().head(12))

    print("\nError severities:")
    print(df["severity"].value_counts())

    print("\nNumber of translation systems:")
    print(df["system"].nunique())

    print("\nEmpty source sentences:")
    print((df["source"] == "").sum())

    print("\nEmpty translations:")
    print((df["target"] == "").sum())

    print()
