"""
Random Forest classifier for FBML detection.

Uses the same processed train/validation/test splits, fbml target, and
feature columns as the logistic regression baseline. Hyperparameters are
selected on the validation split only. Final metrics are reported on the
held-out 2023 test split, then compared with the saved logistic regression
results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from models.logistic_regression import (
    CATEGORICAL_FEATURES,
    CLASS_NAMES,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET,
    build_preprocessor,
    class_balance_summary,
    compute_metrics,
    features_and_labels,
    load_splits,
    print_metrics,
    save_error_analysis,
)

# Tuned on validation only; test set is never used for selection.
# n_estimators is fixed so the search compares regularization, not forest size.
PARAM_GRID = {
    "n_estimators": [200],
    "max_depth": [10, None],
    "min_samples_leaf": [1, 5],
    "class_weight": [None, "balanced"],
}

LR_METRICS_PATH = RESULTS_DIR / "logistic_regression_metrics.json"
LR_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"


def build_model(
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    class_weight=None,
) -> Pipeline:
    """Create preprocessing + Random Forest pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight=class_weight,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _weight_label(class_weight) -> str:
    return "balanced" if class_weight == "balanced" else "none"


def tune_hyperparameters(
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> tuple[Pipeline, dict]:
    """
    Select depth, leaf size, and class weight using validation FBML F1.

    Same selection rule as the logistic regression baseline: higher FBML F1
    wins, and a near-tie is broken by higher FBML recall. The test set is
    never used for selection.
    """
    X_train, y_train = features_and_labels(train)
    X_val, y_val = features_and_labels(val)

    best_score = -np.inf
    best_params = None
    best_model = None
    tuning_rows = []

    print("Tuning hyperparameters on validation split (metric: FBML F1)...")
    for n_estimators in PARAM_GRID["n_estimators"]:
        for max_depth in PARAM_GRID["max_depth"]:
            for min_samples_leaf in PARAM_GRID["min_samples_leaf"]:
                for class_weight in PARAM_GRID["class_weight"]:
                    model = build_model(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        class_weight=class_weight,
                    )
                    model.fit(X_train, y_train)
                    y_prob = model.predict_proba(X_val)[:, POSITIVE_LABEL]
                    y_pred = model.predict(X_val)
                    row_metrics = compute_metrics(y_val, y_pred, y_prob)
                    row = {
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "min_samples_leaf": min_samples_leaf,
                        "class_weight": _weight_label(class_weight),
                        "val_f1_fbml": row_metrics["f1_fbml"],
                        "val_recall_fbml": row_metrics["recall_fbml"],
                        "val_precision_fbml": row_metrics["precision_fbml"],
                        "val_accuracy": row_metrics["accuracy"],
                        "val_pr_auc": row_metrics["pr_auc"],
                    }
                    tuning_rows.append(row)
                    depth_label = "None" if max_depth is None else str(max_depth)
                    print(
                        f"  depth={depth_label:<4} "
                        f"min_leaf={min_samples_leaf:<2} "
                        f"class_weight={row['class_weight']:<8} "
                        f"F1(FBML)={row['val_f1_fbml']:.4f}  "
                        f"Recall(FBML)={row['val_recall_fbml']:.4f}  "
                        f"PR-AUC={row['val_pr_auc']:.4f}"
                    )
                    better = row["val_f1_fbml"] > best_score + 1e-6 or (
                        abs(row["val_f1_fbml"] - best_score) <= 1e-6
                        and best_params is not None
                        and row["val_recall_fbml"]
                        > best_params["val_recall_fbml"]
                    )
                    if better:
                        best_score = row["val_f1_fbml"]
                        best_params = {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "class_weight": class_weight,
                            "val_f1_fbml": row["val_f1_fbml"],
                            "val_recall_fbml": row["val_recall_fbml"],
                            "val_precision_fbml": row["val_precision_fbml"],
                            "val_accuracy": row["val_accuracy"],
                            "val_pr_auc": row["val_pr_auc"],
                        }
                        best_model = model

    assert best_model is not None and best_params is not None
    depth_label = (
        "None" if best_params["max_depth"] is None else best_params["max_depth"]
    )
    print(
        f"\nBest validation params: n_estimators={best_params['n_estimators']}, "
        f"max_depth={depth_label}, "
        f"min_samples_leaf={best_params['min_samples_leaf']}, "
        f"class_weight={_weight_label(best_params['class_weight'])}, "
        f"F1(FBML)={best_params['val_f1_fbml']:.4f}, "
        f"Recall(FBML)={best_params['val_recall_fbml']:.4f}"
    )
    return best_model, {
        "best_params": {
            "n_estimators": best_params["n_estimators"],
            "max_depth": best_params["max_depth"],
            "min_samples_leaf": best_params["min_samples_leaf"],
            "class_weight": (
                "balanced"
                if best_params["class_weight"] == "balanced"
                else None
            ),
            "selection_metric": "val_f1_fbml",
            "val_f1_fbml": best_params["val_f1_fbml"],
            "val_recall_fbml": best_params["val_recall_fbml"],
            "val_precision_fbml": best_params["val_precision_fbml"],
            "val_accuracy": best_params["val_accuracy"],
            "val_pr_auc": best_params["val_pr_auc"],
        },
        "tuning_results": tuning_rows,
    }


def metrics_by_lang_pair(
    test: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """Precision, recall, F1, and accuracy within each language pair."""
    grouped = {}
    for lang_pair, index in test.groupby("lang_pair").groups.items():
        idx = list(index)
        positions = test.index.get_indexer(idx)
        metrics = compute_metrics(
            test.loc[idx, TARGET],
            y_pred[positions],
            y_prob[positions],
        )
        grouped[str(lang_pair)] = {
            "n": int(len(idx)),
            "fbml_rate": float(test.loc[idx, TARGET].mean()),
            "accuracy": metrics["accuracy"],
            "precision_fbml": metrics["precision_fbml"],
            "recall_fbml": metrics["recall_fbml"],
            "f1_fbml": metrics["f1_fbml"],
            "pr_auc": metrics["pr_auc"],
        }
    return grouped


def feature_importance_tables(model: Pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mean decrease in impurity, at the transformed-feature level and summed
    back to the original input columns.
    """
    preprocess = model.named_steps["preprocess"]
    clf = model.named_steps["clf"]
    names = preprocess.get_feature_names_out()
    importances = clf.feature_importances_

    detailed = (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    detailed["original_feature"] = detailed["feature"].map(_original_feature_name)

    aggregated = (
        detailed.groupby("original_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return detailed, aggregated


def _original_feature_name(transformed_name: str) -> str:
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__") :]
    if transformed_name.startswith("cat__"):
        rest = transformed_name[len("cat__") :]
        for column in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if rest == column or rest.startswith(column + "_"):
                return column
    return transformed_name


def plot_confusion_matrix(cm: list[list[int]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Random Forest Confusion Matrix (Test Set)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(aggregated: pd.DataFrame, output_path: Path) -> None:
    """Bar chart of impurity importance summed to the original inputs."""
    ordered = aggregated.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(ordered["original_feature"], ordered["importance"], color="#238b45")
    ax.set_xlabel("Mean decrease in impurity (share of total)")
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlim(0, max(ordered["importance"].max() * 1.15, 0.01))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    rf_metrics: dict,
    lr_metrics: dict,
    output_path: Path,
) -> None:
    """Compare Random Forest with the logistic regression baseline."""
    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "PR-AUC",
    ]
    rf_values = [
        rf_metrics["accuracy"],
        rf_metrics["precision_fbml"],
        rf_metrics["recall_fbml"],
        rf_metrics["f1_fbml"],
        rf_metrics["pr_auc"],
    ]
    lr_values = [
        lr_metrics["accuracy"],
        lr_metrics["precision_fbml"],
        lr_metrics["recall_fbml"],
        lr_metrics["f1_fbml"],
        lr_metrics["pr_auc"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars_rf = ax.bar(
        x - width / 2,
        rf_values,
        width,
        label="Random Forest",
        color="#238b45",
    )
    bars_lr = ax.bar(
        x + width / 2,
        lr_values,
        width,
        label="Logistic Regression",
        color="#2c7fb8",
    )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_title(
        "Random Forest vs Logistic Regression (Test Set)\n"
        "(Precision / Recall / F1 are for the FBML class)"
    )
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (bars_rf, bars_lr):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_logistic_regression_test_metrics() -> dict:
    if not LR_METRICS_PATH.exists():
        raise FileNotFoundError(
            "Missing logistic regression metrics at "
            f"{LR_METRICS_PATH}. Run models/logistic_regression.py first."
        )
    with LR_METRICS_PATH.open(encoding="utf-8") as f:
        payload = json.load(f)
    return payload["test_metrics"]


def logistic_regression_by_lang_pair(test: pd.DataFrame) -> dict | None:
    """Score the saved baseline on the same test rows, split by language."""
    if not LR_MODEL_PATH.exists():
        print(
            "Saved logistic regression model not found; "
            "skipping per-language comparison."
        )
        return None
    try:
        lr_model = joblib.load(LR_MODEL_PATH)
        X_test, _ = features_and_labels(test)
        y_pred = lr_model.predict(X_test)
        y_prob = lr_model.predict_proba(X_test)[:, POSITIVE_LABEL]
    except Exception as exc:
        print(
            "Could not score the saved logistic regression model "
            f"({type(exc).__name__}: {exc}). "
            "Overall comparison still uses the saved metrics JSON."
        )
        return None
    return metrics_by_lang_pair(test, y_pred, y_prob)


def _public_metrics(metrics: dict) -> dict:
    """Drop the long classification_report from comparison summaries."""
    return {
        key: value
        for key, value in metrics.items()
        if key != "classification_report"
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test = load_splits()
    print(
        f"Loaded splits — train: {len(train):,}, "
        f"val: {len(val):,}, test: {len(test):,}"
    )
    print(f"Features: {FEATURE_COLUMNS}")
    print(f"Target: {TARGET} (1=FBML, 0=non-FBML)")

    model, tuning_info = tune_hyperparameters(train, val)

    X_test, y_test = features_and_labels(test)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, POSITIVE_LABEL]
    rf_metrics = compute_metrics(y_test, y_pred, y_prob)
    print_metrics("Random Forest — Test Set", rf_metrics)

    lr_metrics = load_logistic_regression_test_metrics()
    print_metrics("Logistic Regression — Test Set (saved)", lr_metrics)

    by_lang = metrics_by_lang_pair(test, y_pred, y_prob)
    lr_by_lang = logistic_regression_by_lang_pair(test)
    print("\nRandom Forest by language pair:")
    for lang_pair, row in by_lang.items():
        print(
            f"  {lang_pair}: n={row['n']:,}  "
            f"acc={row['accuracy']:.4f}  "
            f"P={row['precision_fbml']:.4f}  "
            f"R={row['recall_fbml']:.4f}  "
            f"F1={row['f1_fbml']:.4f}"
        )

    error_summary = save_error_analysis(
        test=test,
        y_pred=y_pred,
        y_prob=y_prob,
        output_csv=RESULTS_DIR / "random_forest_error_analysis.csv",
    )
    print("\nError analysis summary:")
    print(f"  False positives: {error_summary['false_positives']:,}")
    print(f"  False negatives: {error_summary['false_negatives']:,}")

    detailed, aggregated = feature_importance_tables(model)
    print("\nFeature importance (original inputs):")
    for _, row in aggregated.iterrows():
        print(f"  {row['original_feature']:<24} {row['importance']:.4f}")

    plot_confusion_matrix(
        rf_metrics["confusion_matrix"],
        FIGURES_DIR / "random_forest_confusion_matrix.png",
    )
    plot_feature_importance(
        aggregated,
        FIGURES_DIR / "random_forest_feature_importance.png",
    )
    plot_model_comparison(
        rf_metrics,
        lr_metrics,
        FIGURES_DIR / "random_forest_vs_logistic_regression.png",
    )

    model_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(model, model_path, compress=3)

    payload = {
        "model": "random_forest",
        "target": TARGET,
        "positive_class": "FBML (1)",
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "random_state": RANDOM_STATE,
        "class_balance": class_balance_summary(train, val, test),
        "hyperparameter_tuning": tuning_info,
        "test_metrics": rf_metrics,
        "test_metrics_by_lang_pair": by_lang,
        "logistic_regression_test_metrics": _public_metrics(lr_metrics),
        "logistic_regression_test_metrics_by_lang_pair": lr_by_lang,
        "feature_importance": {
            "aggregated": aggregated.to_dict(orient="records"),
            "top_transformed": detailed.head(15).to_dict(orient="records"),
        },
        "error_analysis": error_summary,
        "artifacts": {
            "model": str(model_path.relative_to(ROOT)),
            "confusion_matrix": "results/figures/random_forest_confusion_matrix.png",
            "feature_importance": "results/figures/random_forest_feature_importance.png",
            "model_comparison": "results/figures/random_forest_vs_logistic_regression.png",
            "error_analysis_csv": "results/random_forest_error_analysis.csv",
        },
    }

    metrics_path = RESULTS_DIR / "random_forest_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved artifacts:")
    print(f"  Model:   {model_path}")
    print(f"  Metrics: {metrics_path}")
    print(f"  Figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
