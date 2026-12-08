"""
Logistic Regression baseline for FBML detection.

Uses Sriya's processed train/validation/test splits in
data/processed/{train,val,test}.csv. The target is the binary
`fbml` label:

  1 = Fluent But Meaning-Lacking (major accuracy error, no major fluency error)
  0 = non-FBML (neither major accuracy nor major fluency error)

Hyperparameters are selected on the validation split only.
Final metrics are reported on the held-out 2023 test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models" / "artifacts"

RANDOM_STATE = 42
TARGET = "fbml"
POSITIVE_LABEL = 1
CLASS_NAMES = ["Non-FBML", "FBML"]

NUMERIC_FEATURES = [
    "source_char_len",
    "translation_char_len",
    "source_word_count",
    "translation_word_count",
    "length_ratio",
    "digit_count_diff",
    "punct_count_diff",
]
CATEGORICAL_FEATURES = [
    "lang_pair",
    "system",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Tuned on validation only; test set is never used for selection.
PARAM_GRID = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "class_weight": [None, "balanced"],
}


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Sriya's processed train/validation/test CSVs."""
    paths = {
        "train": DATA_DIR / "train.csv",
        "val": DATA_DIR / "val.csv",
        "test": DATA_DIR / "test.csv",
    }
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing processed splits: "
            + ", ".join(missing)
            + ". Run scripts/prepare_splits.py first."
        )

    splits = {
        name: pd.read_csv(path, keep_default_na=False)
        for name, path in paths.items()
    }

    required = FEATURE_COLUMNS + [TARGET, "source", "translation"]
    for name, df in splits.items():
        absent = set(required) - set(df.columns)
        if absent:
            raise ValueError(f"{name}.csv missing columns: {sorted(absent)}")
        df[TARGET] = df[TARGET].astype(int)
        if set(df[TARGET].unique()) - {0, 1}:
            raise ValueError(f"{name}.csv has unexpected {TARGET} values.")

    return splits["train"], splits["val"], splits["test"]


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features and one-hot encode categoricals."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_model(C: float = 1.0, class_weight=None) -> Pipeline:
    """Create preprocessing + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def features_and_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURE_COLUMNS].copy(), df[TARGET].copy()


def tune_hyperparameters(
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> tuple[Pipeline, dict]:
    """
    Select C and class_weight using validation FBML F1-score.

    FBML F1 prioritizes the minority semantic-error class under imbalance,
    while still penalizing low precision. PR-AUC and recall are logged for
    transparency. The test set is never used for selection.
    """
    X_train, y_train = features_and_labels(train)
    X_val, y_val = features_and_labels(val)

    best_score = -np.inf
    best_params = None
    best_model = None
    tuning_rows = []

    print("Tuning hyperparameters on validation split (metric: FBML F1)...")
    for C in PARAM_GRID["C"]:
        for class_weight in PARAM_GRID["class_weight"]:
            model = build_model(C=C, class_weight=class_weight)
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_val)[:, POSITIVE_LABEL]
            pr_auc = average_precision_score(y_val, y_prob)
            y_pred = model.predict(X_val)
            f1_fbml = float(
                f1_score(y_val, y_pred, pos_label=POSITIVE_LABEL)
            )
            recall_fbml = float(
                recall_score(y_val, y_pred, pos_label=POSITIVE_LABEL)
            )
            row = {
                "C": C,
                "class_weight": (
                    "balanced" if class_weight == "balanced" else "none"
                ),
                "val_pr_auc": float(pr_auc),
                "val_f1_fbml": f1_fbml,
                "val_recall_fbml": recall_fbml,
            }
            tuning_rows.append(row)
            print(
                f"  C={C:<6} class_weight={row['class_weight']:<8} "
                f"F1(FBML)={f1_fbml:.4f}  Recall(FBML)={recall_fbml:.4f}  "
                f"PR-AUC={pr_auc:.4f}"
            )
            # Prefer higher FBML F1; break near-ties with higher recall.
            better = f1_fbml > best_score + 1e-6 or (
                abs(f1_fbml - best_score) <= 1e-6
                and best_params is not None
                and recall_fbml > best_params["val_recall_fbml"]
            )
            if better:
                best_score = f1_fbml
                best_params = {
                    "C": C,
                    "class_weight": class_weight,
                    "val_f1_fbml": f1_fbml,
                    "val_recall_fbml": recall_fbml,
                    "val_pr_auc": float(pr_auc),
                }
                best_model = model

    assert best_model is not None and best_params is not None
    print(
        f"\nBest validation params: C={best_params['C']}, "
        f"class_weight={best_params['class_weight'] or 'none'}, "
        f"F1(FBML)={best_params['val_f1_fbml']:.4f}, "
        f"Recall(FBML)={best_params['val_recall_fbml']:.4f}"
    )
    return best_model, {
        "best_params": {
            "C": best_params["C"],
            "class_weight": (
                "balanced"
                if best_params["class_weight"] == "balanced"
                else None
            ),
            "selection_metric": "val_f1_fbml",
            "val_f1_fbml": best_params["val_f1_fbml"],
            "val_recall_fbml": best_params["val_recall_fbml"],
            "val_pr_auc": best_params["val_pr_auc"],
        },
        "tuning_results": tuning_rows,
    }


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict:
    """Compute binary classification metrics with FBML as the positive class."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(
                y_true, y_pred, average="weighted", zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "precision_fbml": float(
            precision_score(
                y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0
            )
        ),
        "recall_fbml": float(
            recall_score(
                y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0
            )
        ),
        "f1_fbml": float(
            f1_score(
                y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0
            )
        ),
        "precision_non_fbml": float(
            precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "recall_non_fbml": float(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "f1_non_fbml": float(
            f1_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))

    return metrics


def print_metrics(title: str, metrics: dict) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"F1 (macro):         {metrics['f1_macro']:.4f}")
    print(f"Precision (FBML):   {metrics['precision_fbml']:.4f}")
    print(f"Recall (FBML):      {metrics['recall_fbml']:.4f}")
    print(f"F1 (FBML):          {metrics['f1_fbml']:.4f}")
    if "roc_auc" in metrics:
        print(f"ROC-AUC:            {metrics['roc_auc']:.4f}")
        print(f"PR-AUC:             {metrics['pr_auc']:.4f}")
    print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
    print(np.array(metrics["confusion_matrix"]))
    print("\nClassification report:")
    print(_format_report(metrics["classification_report"]))


def _format_report(report: dict) -> str:
    lines = [
        f"{'':>12} {'precision':>10} {'recall':>10} {'f1-score':>10} "
        f"{'support':>10}"
    ]
    for label in CLASS_NAMES + ["macro avg", "weighted avg"]:
        row = report[label]
        lines.append(
            f"{label:>12} {row['precision']:10.4f} {row['recall']:10.4f} "
            f"{row['f1-score']:10.4f} {int(row['support']):10d}"
        )
    lines.append(f"{'accuracy':>12} {report['accuracy']:10.4f}")
    return "\n".join(lines)


def train_majority_baseline(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    """Majority-class DummyClassifier for naive-baseline comparison."""
    X_train, y_train = features_and_labels(train)
    X_test, y_test = features_and_labels(test)

    baseline = DummyClassifier(
        strategy="most_frequent",
        random_state=RANDOM_STATE,
    )
    # DummyClassifier ignores features, but fitting keeps the API consistent.
    baseline.fit(X_train, y_train)
    y_pred = baseline.predict(X_test)
    y_prob = baseline.predict_proba(X_test)[:, POSITIVE_LABEL]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    return metrics


def plot_confusion_matrix(cm: list[list[int]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Logistic Regression Confusion Matrix (Test Set)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_comparison(
    lr_metrics: dict,
    baseline_metrics: dict,
    output_path: Path,
) -> None:
    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    # FBML-class precision/recall/F1; accuracy is overall.
    lr_values = [
        lr_metrics["accuracy"],
        lr_metrics["precision_fbml"],
        lr_metrics["recall_fbml"],
        lr_metrics["f1_fbml"],
    ]
    baseline_values = [
        baseline_metrics["accuracy"],
        baseline_metrics["precision_fbml"],
        baseline_metrics["recall_fbml"],
        baseline_metrics["f1_fbml"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars1 = ax.bar(
        x - width / 2,
        lr_values,
        width,
        label="Logistic Regression",
        color="#2c7fb8",
    )
    bars2 = ax.bar(
        x + width / 2,
        baseline_values,
        width,
        label="Majority-class baseline",
        color="#7f7f7f",
    )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_title(
        "Logistic Regression vs Majority Baseline\n"
        "(Precision / Recall / F1 are for the FBML class)"
    )
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (bars1, bars2):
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


def plot_roc_curve(
    y_true: pd.Series,
    y_prob: np.ndarray,
    roc_auc: float,
    output_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2c7fb8", lw=2, label=f"ROC-AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Logistic Regression ROC Curve (Test Set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(
    y_true: pd.Series,
    y_prob: np.ndarray,
    pr_auc: float,
    output_path: Path,
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    baseline_rate = float(np.mean(y_true == POSITIVE_LABEL))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        recall,
        precision,
        color="#2c7fb8",
        lw=2,
        label=f"PR-AUC = {pr_auc:.3f}",
    )
    ax.hlines(
        baseline_rate,
        0,
        1,
        colors="gray",
        linestyles="--",
        label=f"FBML base rate = {baseline_rate:.3f}",
    )
    ax.set_xlabel("Recall (FBML)")
    ax.set_ylabel("Precision (FBML)")
    ax.set_title("Logistic Regression Precision-Recall Curve (Test Set)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_coefficients(model: Pipeline, output_path: Path, top_n: int = 20) -> None:
    """Visualize the largest-magnitude Logistic Regression coefficients."""
    preprocess = model.named_steps["preprocess"]
    clf = model.named_steps["clf"]
    feature_names = preprocess.get_feature_names_out()
    coefficients = clf.coef_.ravel()

    coef_df = (
        pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
        .assign(abs_coefficient=lambda d: d["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .head(top_n)
        .sort_values("coefficient")
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    colors = [
        "#d73027" if c < 0 else "#1a9850" for c in coef_df["coefficient"]
    ]
    ax.barh(coef_df["feature"], coef_df["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (log-odds contribution to FBML)")
    ax.set_title(f"Top {top_n} Logistic Regression Coefficients")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_error_analysis(
    test: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_csv: Path,
    sample_size: int = 25,
) -> dict:
    """
    Count FP/FN and save sample misclassifications for qualitative review.

    Does not claim fine-grained error subtypes beyond the FBML label.
    """
    analysis = test[
        [
            "year",
            "lang_pair",
            "system",
            "document_id",
            "segment_id",
            "source",
            "translation",
            TARGET,
        ]
    ].copy()
    analysis["predicted_fbml"] = y_pred
    analysis["prob_fbml"] = y_prob
    analysis["error_type"] = "correct"
    analysis.loc[
        (analysis[TARGET] == 0) & (analysis["predicted_fbml"] == 1),
        "error_type",
    ] = "false_positive"
    analysis.loc[
        (analysis[TARGET] == 1) & (analysis["predicted_fbml"] == 0),
        "error_type",
    ] = "false_negative"

    fp = analysis[analysis["error_type"] == "false_positive"]
    fn = analysis[analysis["error_type"] == "false_negative"]

    summary = {
        "false_positives": int(len(fp)),
        "false_negatives": int(len(fn)),
        "false_positive_rate_among_non_fbml": float(
            len(fp) / max((analysis[TARGET] == 0).sum(), 1)
        ),
        "false_negative_rate_among_fbml": float(
            len(fn) / max((analysis[TARGET] == 1).sum(), 1)
        ),
        "errors_by_lang_pair": (
            analysis[analysis["error_type"] != "correct"]
            .groupby(["lang_pair", "error_type"])
            .size()
            .unstack(fill_value=0)
            .to_dict()
        ),
    }

    # Stratified sample of misclassifications for qualitative inspection.
    samples = []
    for error_type, group in [("false_positive", fp), ("false_negative", fn)]:
        if group.empty:
            continue
        n = min(sample_size, len(group))
        sample = group.sample(n=n, random_state=RANDOM_STATE)
        samples.append(sample)

    if samples:
        sample_df = pd.concat(samples, ignore_index=True)
    else:
        sample_df = analysis.head(0)

    sample_df.to_csv(output_csv, index=False)
    return summary


def class_balance_summary(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    def _counts(df: pd.DataFrame) -> dict:
        counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
        return {
            "n": int(len(df)),
            "non_fbml": int(counts.loc[0]),
            "fbml": int(counts.loc[1]),
            "fbml_rate": float(counts.loc[1] / len(df)),
        }

    return {
        "train": _counts(train),
        "val": _counts(val),
        "test": _counts(test),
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
    lr_metrics = compute_metrics(y_test, y_pred, y_prob)
    print_metrics("Logistic Regression — Test Set", lr_metrics)

    baseline_metrics = train_majority_baseline(train, test)
    print_metrics("Majority-class Baseline — Test Set", baseline_metrics)

    error_summary = save_error_analysis(
        test=test,
        y_pred=y_pred,
        y_prob=y_prob,
        output_csv=RESULTS_DIR / "logistic_regression_error_analysis.csv",
    )
    print("\nError analysis summary:")
    print(f"  False positives: {error_summary['false_positives']:,}")
    print(f"  False negatives: {error_summary['false_negatives']:,}")
    print(
        "  FP rate among non-FBML: "
        f"{error_summary['false_positive_rate_among_non_fbml']:.4f}"
    )
    print(
        "  FN rate among FBML: "
        f"{error_summary['false_negative_rate_among_fbml']:.4f}"
    )

    # Figures
    plot_confusion_matrix(
        lr_metrics["confusion_matrix"],
        FIGURES_DIR / "logistic_regression_confusion_matrix.png",
    )
    plot_baseline_comparison(
        lr_metrics,
        baseline_metrics,
        FIGURES_DIR / "logistic_regression_baseline_comparison.png",
    )
    plot_roc_curve(
        y_test,
        y_prob,
        lr_metrics["roc_auc"],
        FIGURES_DIR / "logistic_regression_roc_curve.png",
    )
    plot_pr_curve(
        y_test,
        y_prob,
        lr_metrics["pr_auc"],
        FIGURES_DIR / "logistic_regression_pr_curve.png",
    )
    plot_coefficients(
        model,
        FIGURES_DIR / "logistic_regression_coefficients.png",
    )

    # Persist model and metrics
    model_path = MODELS_DIR / "logistic_regression.joblib"
    joblib.dump(model, model_path)

    payload = {
        "model": "logistic_regression",
        "target": TARGET,
        "positive_class": "FBML (1)",
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "random_state": RANDOM_STATE,
        "class_balance": class_balance_summary(train, val, test),
        "hyperparameter_tuning": tuning_info,
        "test_metrics": lr_metrics,
        "majority_baseline_test_metrics": baseline_metrics,
        "error_analysis": error_summary,
        "artifacts": {
            "model": str(model_path.relative_to(ROOT)),
            "confusion_matrix": str(
                (
                    FIGURES_DIR / "logistic_regression_confusion_matrix.png"
                ).relative_to(ROOT)
            ),
            "baseline_comparison": str(
                (
                    FIGURES_DIR
                    / "logistic_regression_baseline_comparison.png"
                ).relative_to(ROOT)
            ),
            "roc_curve": str(
                (
                    FIGURES_DIR / "logistic_regression_roc_curve.png"
                ).relative_to(ROOT)
            ),
            "pr_curve": str(
                (FIGURES_DIR / "logistic_regression_pr_curve.png").relative_to(
                    ROOT
                )
            ),
            "coefficients": str(
                (
                    FIGURES_DIR / "logistic_regression_coefficients.png"
                ).relative_to(ROOT)
            ),
            "error_analysis_csv": str(
                (
                    RESULTS_DIR / "logistic_regression_error_analysis.csv"
                ).relative_to(ROOT)
            ),
        },
    }

    metrics_path = RESULTS_DIR / "logistic_regression_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\nSaved artifacts:")
    print(f"  Model:   {model_path}")
    print(f"  Metrics: {metrics_path}")
    print(f"  Figures: {FIGURES_DIR}")
    print(
        "  Errors:  "
        f"{RESULTS_DIR / 'logistic_regression_error_analysis.csv'}"
    )


if __name__ == "__main__":
    main()
