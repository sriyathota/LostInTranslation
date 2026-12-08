"""
Gradient Boosting classifier for FBML detection, plus the final comparison
of all three supervised models.

Uses the same processed train/validation/test splits, fbml target, feature
columns, preprocessing, and selection rule as the logistic regression and
random forest models. Hyperparameters are selected on the validation split
only. Final metrics are reported on the held-out 2023 test split.

After training, the script loads the saved logistic regression and random
forest models, scores them on the same test rows, and draws comparison charts
across all three models.

Run models/logistic_regression.py and models/random_forest.py first.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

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
from models.random_forest import (
    feature_importance_tables,
    metrics_by_lang_pair,
)

# Tuned on validation only; the test set is never used for selection.
# n_estimators is fixed so the search compares tree depth, step size, and
# class weighting rather than ensemble size.
PARAM_GRID = {
    "n_estimators": [200],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5],
    "class_weight": [None, "balanced"],
}

LR_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
MODEL_COLORS = {
    "logistic_regression": "#2c7fb8",
    "random_forest": "#238b45",
    "gradient_boosting": "#d95f0e",
}


def build_model(
    n_estimators: int = 200,
    learning_rate: float = 0.1,
    max_depth: int = 3,
) -> Pipeline:
    """Create preprocessing + Gradient Boosting pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    class_weight,
) -> Pipeline:
    """
    Fit the pipeline.

    GradientBoostingClassifier has no class_weight argument, so "balanced"
    is applied as per-row sample weights (the same weights scikit-learn's
    class_weight="balanced" uses in the other two models).
    """
    if class_weight == "balanced":
        weights = compute_sample_weight(class_weight="balanced", y=y)
        model.fit(X, y, clf__sample_weight=weights)
    else:
        model.fit(X, y)
    return model


def _weight_label(class_weight) -> str:
    return "balanced" if class_weight == "balanced" else "none"


def tune_hyperparameters(
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> tuple[Pipeline, dict]:
    """
    Select learning rate, depth, and class weight using validation FBML F1.

    Same selection rule as the other two models: higher FBML F1 wins, and a
    near-tie is broken by higher FBML recall.
    """
    X_train, y_train = features_and_labels(train)
    X_val, y_val = features_and_labels(val)

    best_params = None
    best_model = None
    best_score = -np.inf
    tuning_rows = []

    print("Tuning hyperparameters on validation split (metric: FBML F1)...")
    for n_estimators in PARAM_GRID["n_estimators"]:
        for learning_rate in PARAM_GRID["learning_rate"]:
            for max_depth in PARAM_GRID["max_depth"]:
                for class_weight in PARAM_GRID["class_weight"]:
                    start = time.time()
                    model = fit_model(
                        build_model(
                            n_estimators=n_estimators,
                            learning_rate=learning_rate,
                            max_depth=max_depth,
                        ),
                        X_train,
                        y_train,
                        class_weight,
                    )
                    fit_seconds = time.time() - start
                    y_prob = model.predict_proba(X_val)[:, POSITIVE_LABEL]
                    y_pred = model.predict(X_val)
                    m = compute_metrics(y_val, y_pred, y_prob)
                    row = {
                        "n_estimators": n_estimators,
                        "learning_rate": learning_rate,
                        "max_depth": max_depth,
                        "class_weight": _weight_label(class_weight),
                        "val_f1_fbml": m["f1_fbml"],
                        "val_recall_fbml": m["recall_fbml"],
                        "val_precision_fbml": m["precision_fbml"],
                        "val_accuracy": m["accuracy"],
                        "val_pr_auc": m["pr_auc"],
                        "fit_seconds": fit_seconds,
                    }
                    tuning_rows.append(row)
                    print(
                        f"  lr={learning_rate:<5} depth={max_depth:<2} "
                        f"class_weight={row['class_weight']:<8} "
                        f"F1(FBML)={row['val_f1_fbml']:.4f}  "
                        f"Recall(FBML)={row['val_recall_fbml']:.4f}  "
                        f"PR-AUC={row['val_pr_auc']:.4f}  "
                        f"({fit_seconds:.0f}s)"
                    )
                    better = row["val_f1_fbml"] > best_score + 1e-6 or (
                        abs(row["val_f1_fbml"] - best_score) <= 1e-6
                        and best_params is not None
                        and row["val_recall_fbml"]
                        > best_params["val_recall_fbml"]
                    )
                    if better:
                        best_score = row["val_f1_fbml"]
                        best_params = dict(row, class_weight=class_weight)
                        best_model = model

    assert best_model is not None and best_params is not None
    print(
        f"\nBest validation params: n_estimators={best_params['n_estimators']}, "
        f"learning_rate={best_params['learning_rate']}, "
        f"max_depth={best_params['max_depth']}, "
        f"class_weight={_weight_label(best_params['class_weight'])}, "
        f"F1(FBML)={best_params['val_f1_fbml']:.4f}, "
        f"Recall(FBML)={best_params['val_recall_fbml']:.4f}"
    )
    best_public = {
        key: value
        for key, value in best_params.items()
        if key not in ("class_weight", "fit_seconds")
    }
    best_public["class_weight"] = (
        "balanced" if best_params["class_weight"] == "balanced" else None
    )
    best_public["selection_metric"] = "val_f1_fbml"
    return best_model, {
        "best_params": best_public,
        "tuning_results": tuning_rows,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_confusion_matrix(cm: list[list[int]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Oranges",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Gradient Boosting Confusion Matrix (Test Set)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(aggregated: pd.DataFrame, output_path: Path) -> None:
    """Bar chart of impurity importance summed to the original inputs."""
    ordered = aggregated.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(
        ordered["original_feature"],
        ordered["importance"],
        color=MODEL_COLORS["gradient_boosting"],
    )
    ax.set_xlabel("Mean decrease in impurity (share of total)")
    ax.set_title("Gradient Boosting Feature Importance")
    ax.set_xlim(0, max(ordered["importance"].max() * 1.15, 0.01))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    all_metrics: dict,
    base_rate: float,
    output_path: Path,
) -> None:
    """Grouped bars: all three supervised models on the test set."""
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision_fbml", "Precision"),
        ("recall_fbml", "Recall"),
        ("f1_fbml", "F1-score"),
        ("pr_auc", "PR-AUC"),
    ]
    names = list(all_metrics.keys())
    x = np.arange(len(metric_keys))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 5.8))
    for i, name in enumerate(names):
        values = [all_metrics[name][key] for key, _ in metric_keys]
        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=MODEL_LABELS[name],
            color=MODEL_COLORS[name],
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                zorder=4,
            )

    # Reference lines for the project goals.
    ax.hlines(
        0.70, x[2] - 1.5 * width, x[2] + 1.5 * width,
        colors="black", linestyles="--", lw=1, zorder=3,
    )
    ax.annotate(
        "goal 0.70", xy=(x[2] + 1.5 * width, 0.70), xytext=(3, -3),
        textcoords="offset points", fontsize=7.5,
    )
    ax.hlines(
        2 * base_rate, x[4] - 1.5 * width, x[4] + 1.5 * width,
        colors="black", linestyles="--", lw=1, zorder=3,
    )
    ax.annotate(
        f"goal {2 * base_rate:.2f}", xy=(x[4] + 1.5 * width, 2 * base_rate),
        xytext=(3, -3), textcoords="offset points", fontsize=7.5,
    )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_title(
        "Supervised Model Comparison (2023 Test Set)\n"
        "(Precision / Recall / F1 are for the FBML class; dashed lines are project goals)"
    )
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(
    y_true: pd.Series,
    probabilities: dict,
    all_metrics: dict,
    output_path: Path,
) -> None:
    """Precision-recall curves for all three models on the same axes."""
    base_rate = float(np.mean(y_true == POSITIVE_LABEL))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, y_prob in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ax.plot(
            recall,
            precision,
            lw=2,
            color=MODEL_COLORS[name],
            label=f"{MODEL_LABELS[name]} (PR-AUC = {all_metrics[name]['pr_auc']:.3f})",
        )
    ax.hlines(
        base_rate, 0, 1, colors="gray", linestyles="--",
        label=f"FBML base rate = {base_rate:.3f}",
    )
    ax.set_xlabel("Recall (FBML)")
    ax.set_ylabel("Precision (FBML)")
    ax.set_title("Precision-Recall Curves, All Models (Test Set)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_lang_pair_comparison(by_lang_all: dict, output_path: Path) -> None:
    """FBML recall and F1 for each model, split by language pair."""
    names = list(by_lang_all.keys())
    lang_pairs = sorted(next(iter(by_lang_all.values())).keys())
    panels = [("recall_fbml", "Recall (FBML)"), ("f1_fbml", "F1 (FBML)")]
    x = np.arange(len(lang_pairs))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for i, name in enumerate(names):
            values = [by_lang_all[name][lp][key] for lp in lang_pairs]
            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=MODEL_LABELS[name],
                color=MODEL_COLORS[name],
            )
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        counts = [
            next(iter(by_lang_all.values()))[lp]["n"] for lp in lang_pairs
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{lp}\n(n={n:,})" for lp, n in zip(lang_pairs, counts)]
        )
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Model Comparison by Language Pair (Test Set)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def score_saved_model(path: Path, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing saved model at {path}. Run models/logistic_regression.py "
            "and models/random_forest.py first."
        )
    model = joblib.load(path)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, POSITIVE_LABEL]
    return y_pred, y_prob


def _public_metrics(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k != "classification_report"}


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

    # --- Gradient Boosting on the test set --------------------------------
    X_test, y_test = features_and_labels(test)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, POSITIVE_LABEL]
    gb_metrics = compute_metrics(y_test, y_pred, y_prob)
    print_metrics("Gradient Boosting — Test Set", gb_metrics)

    by_lang = metrics_by_lang_pair(test, y_pred, y_prob)
    print("\nGradient Boosting by language pair:")
    for lang_pair, row in by_lang.items():
        print(
            f"  {lang_pair}: n={row['n']:,}  acc={row['accuracy']:.4f}  "
            f"P={row['precision_fbml']:.4f}  R={row['recall_fbml']:.4f}  "
            f"F1={row['f1_fbml']:.4f}"
        )

    error_summary = save_error_analysis(
        test=test,
        y_pred=y_pred,
        y_prob=y_prob,
        output_csv=RESULTS_DIR / "gradient_boosting_error_analysis.csv",
    )
    print("\nError analysis summary:")
    print(f"  False positives: {error_summary['false_positives']:,}")
    print(f"  False negatives: {error_summary['false_negatives']:,}")

    detailed, aggregated = feature_importance_tables(model)
    print("\nFeature importance (original inputs):")
    for _, row in aggregated.iterrows():
        print(f"  {row['original_feature']:<24} {row['importance']:.4f}")

    # --- Three-model comparison on the same test rows ----------------------
    lr_pred, lr_prob = score_saved_model(LR_MODEL_PATH, X_test)
    rf_pred, rf_prob = score_saved_model(RF_MODEL_PATH, X_test)
    predictions = {
        "logistic_regression": (lr_pred, lr_prob),
        "random_forest": (rf_pred, rf_prob),
        "gradient_boosting": (y_pred, y_prob),
    }
    all_metrics = {
        name: compute_metrics(y_test, pred, prob)
        for name, (pred, prob) in predictions.items()
    }
    by_lang_all = {
        name: metrics_by_lang_pair(test, pred, prob)
        for name, (pred, prob) in predictions.items()
    }
    base_rate = float(y_test.mean())

    print("\n" + "=" * 60)
    print("All models — Test Set (FBML class)")
    print("=" * 60)
    print(f"{'Model':<22}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'PR-AUC':>8}")
    for name, m in all_metrics.items():
        print(
            f"{MODEL_LABELS[name]:<22}{m['accuracy']:8.3f}"
            f"{m['precision_fbml']:8.3f}{m['recall_fbml']:8.3f}"
            f"{m['f1_fbml']:8.3f}{m['pr_auc']:8.3f}"
        )

    # Validation scores of each model's chosen settings, for the report.
    val_scores = {"gradient_boosting": tuning_info["best_params"]}
    for name in ("logistic_regression", "random_forest"):
        path = RESULTS_DIR / f"{name}_metrics.json"
        if path.exists():
            with path.open(encoding="utf-8") as f:
                val_scores[name] = json.load(f)["hyperparameter_tuning"][
                    "best_params"
                ]

    # --- Figures ----------------------------------------------------------
    plot_confusion_matrix(
        gb_metrics["confusion_matrix"],
        FIGURES_DIR / "gradient_boosting_confusion_matrix.png",
    )
    plot_feature_importance(
        aggregated,
        FIGURES_DIR / "gradient_boosting_feature_importance.png",
    )
    plot_model_comparison(
        all_metrics,
        base_rate,
        FIGURES_DIR / "model_comparison_all.png",
    )
    plot_pr_curves(
        y_test,
        {name: prob for name, (_, prob) in predictions.items()},
        all_metrics,
        FIGURES_DIR / "model_comparison_pr_curves.png",
    )
    plot_lang_pair_comparison(
        by_lang_all,
        FIGURES_DIR / "model_comparison_by_lang_pair.png",
    )

    # --- Save model and metrics -------------------------------------------
    model_path = MODELS_DIR / "gradient_boosting.joblib"
    joblib.dump(model, model_path, compress=3)

    payload = {
        "model": "gradient_boosting",
        "target": TARGET,
        "positive_class": "FBML (1)",
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "random_state": RANDOM_STATE,
        "class_balance": class_balance_summary(train, val, test),
        "hyperparameter_tuning": tuning_info,
        "test_metrics": gb_metrics,
        "test_metrics_by_lang_pair": by_lang,
        "feature_importance": {
            "aggregated": aggregated.to_dict(orient="records"),
            "top_transformed": detailed.head(15).to_dict(orient="records"),
        },
        "error_analysis": error_summary,
        "artifacts": {
            "model": str(model_path.relative_to(ROOT)),
            "confusion_matrix": "results/figures/gradient_boosting_confusion_matrix.png",
            "feature_importance": "results/figures/gradient_boosting_feature_importance.png",
            "error_analysis_csv": "results/gradient_boosting_error_analysis.csv",
        },
    }
    metrics_path = RESULTS_DIR / "gradient_boosting_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    comparison = {
        "test_set": "2023 held-out test split",
        "n_test": int(len(test)),
        "fbml_base_rate": base_rate,
        "goals": {"recall_fbml": 0.70, "pr_auc": 2 * base_rate},
        "test_metrics": {
            name: _public_metrics(m) for name, m in all_metrics.items()
        },
        "test_metrics_by_lang_pair": by_lang_all,
        "validation_best_params": val_scores,
        "figures": {
            "overall": "results/figures/model_comparison_all.png",
            "pr_curves": "results/figures/model_comparison_pr_curves.png",
            "by_lang_pair": "results/figures/model_comparison_by_lang_pair.png",
        },
    }
    comparison_path = RESULTS_DIR / "model_comparison.json"
    with comparison_path.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print("\nSaved artifacts:")
    print(f"  Model:      {model_path}")
    print(f"  Metrics:    {metrics_path}")
    print(f"  Comparison: {comparison_path}")
    print(f"  Figures:    {FIGURES_DIR}")


if __name__ == "__main__":
    main()
