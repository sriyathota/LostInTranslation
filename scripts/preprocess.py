
from pathlib import Path
import csv
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

KEY = [
    "year", "lang_pair", "system",
    "document_id", "segment_id",
    "source", "translation"
]

def clean_text(text):
    text = str(text).strip()
    text = re.sub(r"</?v>", "", text, flags=re.IGNORECASE)
    return text


def process_file(file):
    print(f"\nProcessing {file.name}")

    df = pd.read_csv(
        file,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        engine="python",
        quoting=csv.QUOTE_NONE
    )

    year = re.search(r"202[0-3]", file.name).group()
    lang_pair = "en-de" if "_ende" in file.name else "zh-en"

    # Standardize column names across dataset years.
    if "doc_id" in df.columns:
        df["document_id"] = df["doc_id"]
        df["segment_id"] = df["seg_id"]
    else:
        df["document_id"] = df["doc"]
        df["segment_id"] = df["docSegId"]

    df["year"] = int(year)
    df["lang_pair"] = lang_pair

    # Clean text while preserving its actual words.
    df["source"] = df["source"].map(clean_text)
    df["translation"] = df["target"].map(clean_text)

    # Normalize annotation fields.
    df["category"] = df["category"].str.strip().str.lower()
    df["severity"] = df["severity"].str.strip().str.lower()
    df["rater"] = df["rater"].str.strip()

    # Exclude human-reference translations.
    reference = df["system"].str.match(
        r"^(human|ref)([-_.]|$)", case=False, na=False
    )
    df = df.loc[~reference].copy()

    # Remove records without source or translation text.
    df = df[
        (df["source"] != "") &
        (df["translation"] != "")
    ].copy()

    print("Annotation rows:", len(df))

    # Identify major translation accuracy errors.
    df["major_accuracy"] = (
        df["category"].str.startswith("accuracy") &
        df["severity"].eq("major")
    )

    # Identify major grammatical/fluency errors.
    df["major_fluency"] = (
        df["category"].str.startswith("fluency") &
        df["severity"].eq("major")
    )

    # Identify unreliable annotation records.
    df["invalid"] = (
        df["severity"].eq("hotw-test") |
        df["category"].isin(["found", "missed"]) |
        df["category"].str.startswith("source issue") |
        df["category"].str.startswith("source error") |
        df["category"].str.startswith("non-translation") |
        ~df["severity"].isin(
            ["major", "minor", "neutral", "no-error"]
        )
    )

    # Combine errors made by the same evaluator
    # on the same translation.
    by_rater = (
        df.groupby(KEY + ["rater"], dropna=False, sort=False)
        .agg(
            major_accuracy=("major_accuracy", "max"),
            major_fluency=("major_fluency", "max"),
            invalid=("invalid", "max")
        )
        .reset_index()
    )

    # A major fluency error makes a case unsuitable
    # for our fluent-translation prediction task.
    by_rater["excluded"] = (
        by_rater["invalid"] | by_rater["major_fluency"]
    )

    by_rater["fbml"] = by_rater["major_accuracy"].astype(int)

    # Merge multiple evaluators' judgments.
    # Keep only eligible cases with agreeing labels.
    translations = (
        by_rater.groupby(KEY, dropna=False, sort=False)
        .agg(
            fbml=("fbml", "first"),
            num_raters=("rater", "nunique"),
            label_versions=("fbml", "nunique"),
            any_excluded=("excluded", "max")
        )
        .reset_index()
    )

    before = len(translations)

    translations = translations[
        (~translations["any_excluded"]) &
        (translations["label_versions"] == 1)
    ].copy()

    translations = translations.drop(
        columns=["label_versions", "any_excluded"]
    )

    print("Unique translations before filtering:", before)
    print("Usable translations:", len(translations))
    print("Excluded translations:", before - len(translations))

    print("FBML distribution:")
    print(translations["fbml"].value_counts().sort_index())

    return translations


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob("*.tsv"))
    if len(files) != 8:
        raise ValueError(f"Expected 8 TSV files, found {len(files)}")

    datasets = [process_file(file) for file in files]
    data = pd.concat(datasets, ignore_index=True)

    output = OUT_DIR / "labeled_translations.csv"
    data.to_csv(output, index=False)

    print("\n" + "=" * 55)
    print("FINAL DATASET SUMMARY")
    print("=" * 55)

    print("Total usable translations:", len(data))

    print("\nFBML label counts:")
    print(data["fbml"].value_counts().sort_index())

    print("\nCounts by year and language pair:")
    print(
        data.groupby(["year", "lang_pair", "fbml"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
