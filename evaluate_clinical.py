"""
Clinical Model Evaluation
Author: Jeffrey Appiagyei (boakyejeff)
GitHub: https://github.com/boakyejeff

Comprehensive evaluation of readmission prediction models including
confusion matrices, ROC curves, calibration analysis, SHAP interpretability,
and clinical utility metrics.
"""

import numpy as np
import pandas as pd
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score, classification_report
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

import torch

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("SHAP not installed. Skipping SHAP analysis.")


# ── Load Models and Data ─────────────────────────────────────────────────────

def load_test_data(
    data_path: str = "data/ehr_data.csv",
    models_dir: str = "models"
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Load and prepare test data."""
    from train_readmission import engineer_features

    df = pd.read_csv(data_path)
    features, feature_cols = engineer_features(df)

    scaler = joblib.load(Path(models_dir) / "scaler.joblib")
    X = scaler.transform(features[feature_cols].values)
    y = features["readmission_30d"].values

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_test, y_test, feature_cols, features


def load_models(models_dir: str = "models") -> dict[str, Any]:
    """Load all trained models."""
    models = {}

    lr_path = Path(models_dir) / "logistic_regression.joblib"
    if lr_path.exists():
        models["Logistic Regression"] = joblib.load(lr_path)

    rf_path = Path(models_dir) / "random_forest.joblib"
    if rf_path.exists():
        models["Random Forest"] = joblib.load(rf_path)

    xgb_path = Path(models_dir) / "xgboost.joblib"
    if xgb_path.exists():
        models["XGBoost"] = joblib.load(xgb_path)

    nn_path = Path(models_dir) / "neural_network.pt"
    if nn_path.exists():
        from train_readmission import ReadmissionNN
        feature_cols_path = Path(models_dir) / "feature_cols.joblib"
        if feature_cols_path.exists():
            input_dim = len(joblib.load(feature_cols_path))
        else:
            input_dim = 56
        nn_model = ReadmissionNN(input_dim)
        nn_model.load_state_dict(torch.load(nn_path, weights_only=True))
        nn_model.eval()
        models["Neural Network"] = nn_model

    return models


def get_predictions(
    model: Any, X: np.ndarray
) -> np.ndarray:
    """Get probability predictions from a model."""
    if isinstance(model, torch.nn.Module):
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            probs = torch.sigmoid(model(X_t)).numpy().flatten()
        return probs
    else:
        return model.predict_proba(X)[:, 1]


# ── Confusion Matrix ─────────────────────────────────────────────────────────

def plot_confusion_matrices(
    models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str = "plots"
):
    """Plot confusion matrices for all models."""
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        y_prob = get_predictions(model, X_test)
        y_pred = (y_prob >= 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Readmit", "Readmit"],
            yticklabels=["No Readmit", "Readmit"],
            cbar=False
        )
        ax.set_title(f"{name}", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")

        tn, fp, fn, tp = cm.ravel()
        ax.text(
            0.5, -0.15,
            f"Sensitivity: {tp/(tp+fn):.2f}  Specificity: {tn/(tn+fp):.2f}",
            transform=ax.transAxes, ha="center", fontsize=9
        )

    plt.suptitle("Confusion Matrices - 30-Day Readmission", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion_matrices.png")


# ── ROC Curves ───────────────────────────────────────────────────────────────

def plot_roc_curves(
    models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str = "plots"
):
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
    for (name, model), color in zip(models.items(), colors):
        y_prob = get_predictions(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auroc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auroc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title("ROC Curves - 30-Day Readmission Prediction", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(Path(output_dir) / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved roc_curves.png")


# ── Calibration Curves ───────────────────────────────────────────────────────

def plot_calibration_curves(
    models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str = "plots"
):
    """Plot calibration curves (reliability diagrams)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    # Calibration curves
    ax = axes[0]
    for (name, model), color in zip(models.items(), colors):
        y_prob = get_predictions(model, X_test)
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, "s-", color=color, lw=2, label=name)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Fraction of Positives", fontsize=11)
    ax.set_title("Calibration Curve", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Probability distributions
    ax = axes[1]
    for (name, model), color in zip(models.items(), colors):
        y_prob = get_predictions(model, X_test)
        ax.hist(y_prob, bins=30, alpha=0.5, color=color, label=name, density=True)

    ax.set_xlabel("Predicted Probability", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Prediction Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Calibration Analysis - 30-Day Readmission", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "calibration_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved calibration_curves.png")


# ── Brier Score Analysis ─────────────────────────────────────────────────────

def compute_brier_scores(
    models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    """Compute Brier scores and decomposition."""
    results = []

    for name, model in models.items():
        y_prob = get_predictions(model, X_test)
        brier = brier_score_loss(y_test, y_prob)

        # Brier decomposition
        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_sums = np.zeros(n_bins)
        bin_true = np.zeros(n_bins)
        bin_count = np.zeros(n_bins)

        for i in range(n_bins):
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
            if i == n_bins - 1:
                mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
            bin_count[i] = mask.sum()
            if bin_count[i] > 0:
                bin_true[i] = y_test[mask].mean()
                bin_sums[i] = y_prob[mask].mean()

        reliability = 0
        for i in range(n_bins):
            if bin_count[i] > 0:
                reliability += bin_count[i] * (bin_sums[i] - bin_true[i]) ** 2
        reliability /= len(y_test)

        resolution = 0
        base_rate = y_test.mean()
        for i in range(n_bins):
            if bin_count[i] > 0:
                resolution += bin_count[i] * (bin_true[i] - base_rate) ** 2
        resolution /= len(y_test)

        uncertainty = base_rate * (1 - base_rate)

        results.append({
            "Model": name,
            "Brier Score": round(brier, 4),
            "Reliability": round(reliability, 4),
            "Resolution": round(resolution, 4),
            "Uncertainty": round(uncertainty, 4),
            "Net Resolution": round(resolution - reliability, 4),
        })

    return pd.DataFrame(results)


def plot_brier_comparison(
    brier_df: pd.DataFrame,
    output_dir: str = "plots"
):
    """Plot Brier score comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
    x = np.arange(len(brier_df))
    bars = ax.bar(x, brier_df["Brier Score"], color=colors[:len(brier_df)], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(brier_df["Model"], rotation=15, ha="right")
    ax.set_ylabel("Brier Score", fontsize=11)
    ax.set_title("Brier Score Comparison (Lower is Better)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    for bar, score in zip(bars, brier_df["Brier Score"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
            f"{score:.4f}", ha="center", va="bottom", fontsize=10
        )

    plt.tight_layout()
    plt.savefig(Path(output_dir) / "brier_scores.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved brier_scores.png")


# ── SHAP Analysis ────────────────────────────────────────────────────────────

def compute_shap_importance(
    model: Any,
    X_test: np.ndarray,
    feature_cols: list[str],
    model_name: str = "XGBoost",
    n_samples: int = 500
) -> pd.DataFrame:
    """Compute SHAP feature importance."""
    if not HAS_SHAP:
        print("SHAP not available. Skipping SHAP analysis.")
        return pd.DataFrame()

    if isinstance(model, torch.nn.Module):
        print(f"SHAP not directly supported for PyTorch models. Using XGBoost as proxy.")
        return pd.DataFrame()

    # Unwrap CalibratedClassifierCV to get the base estimator
    actual_model = model
    if hasattr(model, "calibrated_classifiers_"):
        actual_model = model.calibrated_classifiers_[0].estimator

    # Only tree-based models are supported by TreeExplainer
    if not isinstance(actual_model, (xgb.XGBClassifier,)) and not hasattr(actual_model, "estimators_"):
        print(f"  {model_name}: TreeExplainer not supported for {type(actual_model).__name__}. Skipping.")
        return pd.DataFrame()

    X_sample = X_test[:n_samples] if len(X_test) > n_samples else X_test

    explainer = shap.TreeExplainer(actual_model)
    shap_values = explainer.shap_values(X_sample)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    shap_values = explainer.shap_values(X_sample)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # positive class
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]  # positive class for 3D output

    importance = pd.DataFrame({
        "Feature": feature_cols,
        "Mean |SHAP|": np.abs(shap_values).mean(axis=0),
        "Mean SHAP": shap_values.mean(axis=0),
    })
    importance = importance.sort_values("Mean |SHAP|", ascending=False)

    return importance


def plot_shap_importance(
    shap_df: pd.DataFrame,
    model_name: str = "XGBoost",
    top_n: int = 20,
    output_dir: str = "plots"
):
    """Plot SHAP feature importance."""
    if shap_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    top_features = shap_df.head(top_n)
    y_pos = np.arange(len(top_features))

    colors = ["#F44336" if v > 0 else "#2196F3" for v in top_features["Mean SHAP"]]
    ax.barh(y_pos, top_features["Mean |SHAP|"], color=colors, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features["Feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
    ax.set_title(f"SHAP Feature Importance ({model_name})", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(Path(output_dir) / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved shap_importance.png")


def plot_shap_summary(
    model: Any,
    X_test: np.ndarray,
    feature_cols: list[str],
    model_name: str = "XGBoost",
    n_samples: int = 500,
    output_dir: str = "plots"
):
    """Plot SHAP summary (beeswarm) plot."""
    if not HAS_SHAP:
        return
    if isinstance(model, torch.nn.Module):
        return

    # Unwrap CalibratedClassifierCV
    actual_model = model
    if hasattr(model, "calibrated_classifiers_"):
        actual_model = model.calibrated_classifiers_[0].estimator

    if not isinstance(actual_model, (xgb.XGBClassifier,)) and not hasattr(actual_model, "estimators_"):
        return

    X_sample = X_test[:n_samples] if len(X_test) > n_samples else X_test

    explainer = shap.TreeExplainer(actual_model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure()
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_cols,
        show=False, max_display=20
    )
    plt.title(f"SHAP Summary ({model_name})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved shap_summary.png")


# ── Clinical Threshold Analysis ──────────────────────────────────────────────

def analyze_thresholds(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    output_dir: str = "plots"
):
    """Analyze different classification thresholds."""
    y_prob = get_predictions(model, X_test)

    thresholds = np.arange(0.1, 0.9, 0.05)
    metrics = []

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

        metrics.append({
            "threshold": thresh,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "ppv": ppv,
            "npv": npv,
            "f1": f1,
        })

    metrics_df = pd.DataFrame(metrics)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(metrics_df["threshold"], metrics_df["sensitivity"], "b-", lw=2, label="Sensitivity")
    ax.plot(metrics_df["threshold"], metrics_df["specificity"], "r-", lw=2, label="Specificity")
    ax.plot(metrics_df["threshold"], metrics_df["ppv"], "g--", lw=2, label="PPV")
    ax.plot(metrics_df["threshold"], metrics_df["f1"], "k--", lw=2, label="F1 Score")

    # Find optimal threshold (maximize sensitivity + specificity)
    metrics_df["youden"] = metrics_df["sensitivity"] + metrics_df["specificity"] - 1
    optimal_idx = metrics_df["youden"].idxmax()
    optimal_thresh = metrics_df.loc[optimal_idx, "threshold"]
    ax.axvline(x=optimal_thresh, color="gray", linestyle=":", alpha=0.7)
    ax.text(
        optimal_thresh + 0.01, 0.5,
        f"Optimal: {optimal_thresh:.2f}",
        fontsize=9, color="gray"
    )

    ax.set_xlabel("Classification Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"Threshold Analysis ({model_name})", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.1, 0.9])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(
        Path(output_dir) / f"threshold_analysis_{model_name.lower().replace(' ', '_')}.png",
        dpi=150, bbox_inches="tight"
    )
    plt.close()
    print(f"Saved threshold analysis for {model_name}")


# ── Main Evaluation Pipeline ────────────────────────────────────────────────

def main(data_path: str = "data/ehr_data.csv", models_dir: str = "models", plots_dir: str = "plots"):
    """Run complete clinical evaluation."""
    Path(plots_dir).mkdir(parents=True, exist_ok=True)

    print("Loading data and models...")
    X_test, y_test, feature_cols, features = load_test_data(data_path, models_dir)
    models = load_models(models_dir)

    if not models:
        print("No models found. Run train_readmission.py first.")
        return

    print(f"Loaded {len(models)} models: {list(models.keys())}")

    # Confusion Matrices
    print("\n" + "=" * 60)
    print("CONFUSION MATRICES")
    print("=" * 60)
    plot_confusion_matrices(models, X_test, y_test, plots_dir)

    # ROC Curves
    print("\n" + "=" * 60)
    print("ROC CURVES")
    print("=" * 60)
    plot_roc_curves(models, X_test, y_test, plots_dir)

    # Calibration Curves
    print("\n" + "=" * 60)
    print("CALIBRATION ANALYSIS")
    print("=" * 60)
    plot_calibration_curves(models, X_test, y_test, plots_dir)

    # Brier Scores
    print("\n" + "=" * 60)
    print("BRIER SCORE ANALYSIS")
    print("=" * 60)
    brier_df = compute_brier_scores(models, X_test, y_test)
    print(brier_df.to_string(index=False))
    brier_df.to_csv(Path(plots_dir) / "brier_analysis.csv", index=False)
    plot_brier_comparison(brier_df, plots_dir)

    # SHAP Analysis
    print("\n" + "=" * 60)
    print("SHAP FEATURE IMPORTANCE")
    print("=" * 60)

    for name, model in models.items():
        if isinstance(model, torch.nn.Module):
            continue

        shap_df = compute_shap_importance(model, X_test, feature_cols, name)
        if not shap_df.empty:
            print(f"\n{name} - Top 10 Features:")
            print(shap_df.head(10).to_string(index=False))
            shap_df.to_csv(
                Path(plots_dir) / f"shap_{name.lower().replace(' ', '_')}.csv",
                index=False
            )
            plot_shap_importance(shap_df, name, output_dir=plots_dir)
            plot_shap_summary(model, X_test, feature_cols, name, output_dir=plots_dir)

    # Threshold Analysis
    print("\n" + "=" * 60)
    print("THRESHOLD ANALYSIS")
    print("=" * 60)
    for name, model in models.items():
        analyze_thresholds(model, X_test, y_test, name, plots_dir)

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"All plots saved to {plots_dir}/")
    print("Files generated:")
    for f in sorted(Path(plots_dir).iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate readmission prediction models"
    )
    parser.add_argument(
        "--data", type=str, default="data/ehr_data.csv", help="Input data path"
    )
    parser.add_argument(
        "--models", type=str, default="models", help="Models directory"
    )
    parser.add_argument(
        "--plots", type=str, default="plots", help="Output plots directory"
    )
    args = parser.parse_args()
    main(args.data, args.models, args.plots)
