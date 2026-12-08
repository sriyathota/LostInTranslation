"""
Unsupervised analysis: K-means clustering of FBML translations.

Clusters FBML examples from the 2020–2022 train/validation pool using the
same numerical features as the supervised models, then visualizes clusters
with PCA and reports silhouette score / cluster profiles.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "data" / "processed"
RANDOM_STATE = 42

FEATURE_COLS = [
    "source_char_len",
    "translation_char_len",
    "source_word_count",
    "translation_word_count",
    "length_ratio",
    "digit_count_diff",
    "punct_count_diff",
]

K_CANDIDATES = range(2, 9)


def load_fbml_pool():
    """Load FBML translations from the 2020–2022 train and validation splits."""
    frames = []
    for name in ("train", "val"):
        path = DATA_DIR / f"{name}.csv"
        df = pd.read_csv(path, keep_default_na=False)
        df["split"] = name
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data["fbml"] = data["fbml"].astype(int)
    data["year"] = data["year"].astype(int)

    # Keep only FBML cases from years before the held-out 2023 test set.
    pool = data[(data["fbml"] == 1) & (data["year"] < 2023)].copy()

    for col in FEATURE_COLS:
        pool[col] = pd.to_numeric(pool[col], errors="coerce")

    before = len(pool)
    pool = pool.dropna(subset=FEATURE_COLS).copy()
    dropped = before - len(pool)
    if dropped:
        print(f"Dropped {dropped} rows with missing feature values.")

    return pool


def choose_k(X_scaled):
    """Pick k by maximizing silhouette score over a small candidate range."""
    rows = []
    best_k = None
    best_score = -1.0
    best_model = None

    for k in K_CANDIDATES:
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
        )
        labels = model.fit_predict(X_scaled)
        # Subsample for tractable silhouette on large FBML pools.
        sample_size = min(8000, len(X_scaled))
        score = silhouette_score(
            X_scaled,
            labels,
            sample_size=sample_size,
            random_state=RANDOM_STATE,
        )
        inertia = float(model.inertia_)

        rows.append(
            {
                "k": k,
                "silhouette": float(score),
                "inertia": inertia,
            }
        )
        print(f"k={k}: silhouette={score:.4f}, inertia={inertia:.1f}")

        if score > best_score:
            best_score = score
            best_k = k
            best_model = model

    return best_k, best_model, best_score, pd.DataFrame(rows)


def cluster_profiles(df):
    """Summarize feature means and metadata composition per cluster."""
    size = (
        df.groupby("cluster")
        .size()
        .rename("size")
        .reset_index()
    )
    size["pct"] = (100 * size["size"] / len(df)).round(2)

    feature_means = (
        df.groupby("cluster")[FEATURE_COLS]
        .mean()
        .round(3)
        .reset_index()
    )

    lang = (
        df.groupby(["cluster", "lang_pair"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    return size, feature_means, lang


def plot_pca_clusters(coords, labels, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=labels,
        cmap="tab10",
        s=8,
        alpha=0.55,
        linewidths=0,
    )
    ax.set_title("K-means Clusters of FBML Translations (PCA)")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    legend = ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
        loc="best",
        fontsize=8,
    )
    ax.add_artist(legend)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_silhouette_curve(scores_df, best_k, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        scores_df["k"],
        scores_df["silhouette"],
        marker="o",
        color="#1f4e79",
    )
    ax.axvline(best_k, color="#c0504d", linestyle="--", label=f"best k={best_k}")
    ax.set_title("Silhouette Score vs Number of Clusters")
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(list(scores_df["k"]))
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_cluster_sizes(size_df, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(
        size_df["cluster"].astype(str),
        size_df["size"],
        color="#5b8fad",
    )
    ax.set_title("FBML Cluster Sizes")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Translations")
    for _, row in size_df.iterrows():
        ax.text(
            str(int(row["cluster"])),
            row["size"],
            f"{row['pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool = load_fbml_pool()
    print(f"FBML pool size (train+val, year < 2023): {len(pool):,}")
    print("Language pairs:")
    print(pool["lang_pair"].value_counts().to_string())

    X = pool[FEATURE_COLS].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k, model, best_score, scores_df = choose_k(X_scaled)
    labels = model.labels_
    pool = pool.copy()
    pool["cluster"] = labels

    print(f"\nSelected k={best_k} with silhouette={best_score:.4f}")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_

    size_df, means_df, lang_df = cluster_profiles(pool)

    print("\nCluster sizes:")
    print(size_df.to_string(index=False))
    print("\nFeature means by cluster:")
    print(means_df.to_string(index=False))
    print("\nLanguage-pair counts by cluster:")
    print(lang_df.to_string(index=False))

    # Interpret clusters from language composition and feature means.
    overall = pool[FEATURE_COLS].mean()
    interpretations = []
    for _, row in means_df.iterrows():
        cluster_id = int(row["cluster"])
        notes = []

        lang_row = lang_df.loc[lang_df["cluster"] == cluster_id].iloc[0]
        en_de = int(lang_row.get("en-de", 0))
        zh_en = int(lang_row.get("zh-en", 0))
        total = max(en_de + zh_en, 1)
        if en_de / total >= 0.7:
            notes.append("mostly English–German")
        elif zh_en / total >= 0.7:
            notes.append("mostly Chinese–English")
        else:
            notes.append("mixed language pairs")

        if row["length_ratio"] > overall["length_ratio"] * 1.15:
            notes.append("higher translation/source length ratio")
        elif row["length_ratio"] < overall["length_ratio"] * 0.85:
            notes.append("more balanced source/translation lengths")

        if row["digit_count_diff"] > overall["digit_count_diff"] * 1.25:
            notes.append("more digit mismatches")
        if row["punct_count_diff"] > overall["punct_count_diff"] * 1.25:
            notes.append("more punctuation mismatches")
        if row["translation_char_len"] > overall["translation_char_len"] * 1.35:
            notes.append("especially long translations")
        if row["source_word_count"] > overall["source_word_count"] * 1.5:
            notes.append("longer whitespace-tokenized sources")

        interpretations.append(
            {
                "cluster": cluster_id,
                "n_en_de": en_de,
                "n_zh_en": zh_en,
                "profile": "; ".join(notes),
            }
        )

    # Save assigned clusters for later supervised miss-rate analysis.
    assignment_cols = [
        "year",
        "lang_pair",
        "system",
        "document_id",
        "segment_id",
        "source",
        "translation",
        "fbml",
        "split",
        "cluster",
    ] + FEATURE_COLS
    pool[assignment_cols].to_csv(
        OUT_DIR / "fbml_clusters.csv",
        index=False,
    )

    scores_df.to_csv(OUT_DIR / "kmeans_silhouette_scores.csv", index=False)
    size_df.to_csv(OUT_DIR / "kmeans_cluster_sizes.csv", index=False)
    means_df.to_csv(OUT_DIR / "kmeans_cluster_feature_means.csv", index=False)
    lang_df.to_csv(OUT_DIR / "kmeans_cluster_lang_counts.csv", index=False)

    metrics = {
        "n_fbml_examples": int(len(pool)),
        "features": FEATURE_COLS,
        "best_k": int(best_k),
        "best_silhouette": float(best_score),
        "pca_explained_variance_ratio": [float(x) for x in explained],
        "pca_explained_variance_total": float(explained.sum()),
        "cluster_interpretations": interpretations,
        "note": (
            "Clusters are formed from numerical length/mismatch features on "
            "FBML labels only. They approximate structural translation-error "
            "patterns; semantic embeddings are a planned extension."
        ),
    }
    with open(OUT_DIR / "kmeans_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_pca_clusters(
        coords,
        labels,
        FIG_DIR / "kmeans_pca_clusters.png",
    )
    plot_silhouette_curve(
        scores_df,
        best_k,
        FIG_DIR / "kmeans_silhouette_curve.png",
    )
    plot_cluster_sizes(
        size_df,
        FIG_DIR / "kmeans_cluster_sizes.png",
    )

    print("\nSaved:")
    print("- figures/kmeans_pca_clusters.png")
    print("- figures/kmeans_silhouette_curve.png")
    print("- figures/kmeans_cluster_sizes.png")
    print("- data/processed/fbml_clusters.csv")
    print("- data/processed/kmeans_metrics.json")
    print("- data/processed/kmeans_*.csv summary tables")


if __name__ == "__main__":
    main()
