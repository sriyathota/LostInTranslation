
from pathlib import Path
import re
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
RANDOM_STATE = 42


def word_count(text):
    return len(str(text).split())


def punctuation_count(text):
    return sum(
        unicodedata.category(c).startswith("P")
        for c in str(text)
    )


def digit_count(text):
    return sum(c.isdigit() for c in str(text))


def source_key(df):
    normalized = (
        df["source"].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )
    return df["lang_pair"].astype(str) + "|" + normalized


def add_features(df):
    df = df.copy()

    df["source_char_len"] = df["source"].str.len()
    df["translation_char_len"] = df["translation"].str.len()

    df["source_word_count"] = df["source"].map(word_count)
    df["translation_word_count"] = df["translation"].map(word_count)

    df["length_ratio"] = (
        df["translation_char_len"] /
        df["source_char_len"].replace(0, np.nan)
    )

    df["digit_count_diff"] = (
        df["source"].map(digit_count) -
        df["translation"].map(digit_count)
    ).abs()

    df["punct_count_diff"] = (
        df["source"].map(punctuation_count) -
        df["translation"].map(punctuation_count)
    ).abs()

    return df


def summarize(name, df):
    counts = df["fbml"].value_counts().reindex(
        [0, 1], fill_value=0
    )

    print(f"\n{name}: {len(df):,} translations")
    print(f"Non-FBML: {counts.loc[0]:,}")
    print(f"FBML: {counts.loc[1]:,}")
    print(f"FBML rate: {counts.loc[1] / len(df):.1%}")

    print(df.groupby(
        ["year", "lang_pair", "fbml"]
    ).size().unstack(fill_value=0))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA_DIR / "labeled_translations.csv",
        keep_default_na=False
    )

    required = [
        "year", "lang_pair", "system",
        "document_id", "segment_id",
        "source", "translation", "fbml"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df[
        df["source"].str.strip().ne("") &
        df["translation"].str.strip().ne("")
    ].copy()

    df["fbml"] = df["fbml"].astype(int)
    df = add_features(df)

    # Reserve 2023 as the test dataset.
    train_pool = df[df["year"] < 2023].copy()
    test = df[df["year"] == 2023].copy()

    # Keep translations from the same document together.
    groups = train_pool[
        ["year", "lang_pair", "document_id"]
    ].astype(str).agg("|".join, axis=1)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter.split(
            train_pool,
            train_pool["fbml"],
            groups=groups
        )
    )

    train = train_pool.iloc[train_idx].copy()
    val = train_pool.iloc[val_idx].copy()

    # Prevent identical source sentences crossing splits.
    train_keys = set(source_key(train))

    val = val[
        ~source_key(val).isin(train_keys)
    ].copy()

    test = test[
        ~source_key(test).isin(
            train_keys | set(source_key(val))
        )
    ].copy()

    # Check that all splits contain both classes.
    for subset in [train, val, test]:
        if subset["fbml"].nunique() != 2:
            raise ValueError(
                "A split contains only one target class."
            )

    # Verify no source sentence overlaps.
    assert not (
        set(source_key(train)) & set(source_key(val))
    )
    assert not (
        set(source_key(train)) & set(source_key(test))
    )
    assert not (
        set(source_key(val)) & set(source_key(test))
    )

    # Save the columns used by the team.
    columns = required + [
        "source_char_len",
        "translation_char_len",
        "source_word_count",
        "translation_word_count",
        "length_ratio",
        "digit_count_diff",
        "punct_count_diff"
    ]

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    for name, subset in splits.items():
        subset[columns].to_csv(
            DATA_DIR / f"{name}.csv",
            index=False
        )
        summarize(name, subset)

    # Graph 1: FBML class distribution.
    distribution = pd.DataFrame({
        name: subset["fbml"].value_counts().reindex(
            [0, 1], fill_value=0
        )
        for name, subset in [
            ("Train", train),
            ("Validation", val),
            ("Test", test)
        ]
    }).T

    distribution.columns = ["Non-FBML", "FBML"]

    ax = distribution.plot.bar(
        rot=0, figsize=(8, 5)
    )
    ax.set_title("FBML Class Distribution")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Number of Translations")

    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "class_distribution.png", dpi=160
    )
    plt.close()

    # Graph 2: Translation length distribution.
    max_length = df["translation_char_len"].quantile(0.99)

    fig, ax = plt.subplots(figsize=(8, 5))

    for label, name in [
        (0, "Non-FBML"),
        (1, "FBML")
    ]:
        lengths = df.loc[
            df["fbml"].eq(label) &
            df["translation_char_len"].le(max_length),
            "translation_char_len"
        ]

        ax.hist(
            lengths,
            bins=40,
            density=True,
            alpha=0.5,
            label=name
        )

    ax.set_title("Translation Length Distribution")
    ax.set_xlabel("Translation Length (Characters)")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "sentence_lengths.png", dpi=160
    )
    plt.close()

    print("\nSuccessfully saved all splits and graphs.")


if __name__ == "__main__":
    main()
