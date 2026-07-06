"""
Train Readmission Prediction Models
Author: Jeffrey Appiagyei (boakyejeff)
GitHub: https://github.com/boakyejeff

Feature engineering and model training for 30-day hospital readmission prediction.
Supports Logistic Regression, Random Forest, XGBoost, and Neural Network models.
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, f1_score, brier_score_loss,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ── Feature Engineering ──────────────────────────────────────────────────────

DIABETES_CODES = {"E11"}
HYPERTENSION_CODES = {"I10"}
HEART_FAILURE_CODES = {"I50"}
CKD_CODES = {"N18"}
COPD_CODES = {"J44"}
CANCER_CODES = {"C34"}
PSYCHIATRIC_CODES = {"F32"}

HIGH_RISK_MEDS = {"n_anticoagulant", "n_bronchodilator", "n_antidiabetic"}


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Engineer clinical features from raw EHR data."""
    features = df.copy()

    # Comorbidity flags
    features["has_diabetes"] = features["primary_diagnosis"].isin(DIABETES_CODES).astype(int)
    features["has_hypertension"] = features["primary_diagnosis"].isin(HYPERTENSION_CODES).astype(int)
    features["has_heart_failure"] = features["primary_diagnosis"].isin(HEART_FAILURE_CODES).astype(int)
    features["has_ckd"] = features["primary_diagnosis"].isin(CKD_CODES).astype(int)
    features["has_copd"] = features["primary_diagnosis"].isin(COPD_CODES).astype(int)
    features["has_cancer"] = features["primary_diagnosis"].isin(CANCER_CODES).astype(int)
    features["has_psychiatric"] = features["primary_diagnosis"].isin(PSYCHIATRIC_CODES).astype(int)

    # Comorbidity burden
    features["comorbidity_count"] = (
        features["has_diabetes"] + features["has_hypertension"]
        + features["has_heart_failure"] + features["has_ckd"]
        + features["has_copd"] + features["has_cancer"]
        + features["has_psychiatric"]
    )

    # Medication burden
    features["high_risk_med_count"] = sum(
        features[col] for col in HIGH_RISK_MEDS if col in features.columns
    )
    features["med_per_diagnosis"] = (
        features["total_medications"] / features["n_diagnoses"].clip(lower=1)
    )

    # Lab abnormalities
    features["glucose_elevated"] = (features["glucose"] > 140).astype(int)
    features["hba1c_elevated"] = (features["hba1c"] > 7.0).astype(int)
    features["creatinine_elevated"] = (features["creatinine"] > 1.5).astype(int)
    features["anemia"] = (features["hemoglobin"] < 10.0).astype(int)
    features["leukocytosis"] = (features["wbc"] > 11.0).astype(int)
    features["thrombocytopenia"] = (features["platelets"] < 150).astype(int)
    features["elevated_crp"] = (features["crp"] > 10.0).astype(int)

    # Lab score (count of abnormalities)
    lab_cols = [
        "glucose_elevated", "hba1c_elevated", "creatinine_elevated",
        "anemia", "leukocytosis", "thrombocytopenia", "elevated_crp"
    ]
    features["lab_abnormality_count"] = features[lab_cols].sum(axis=1)

    # Utilization patterns
    features["total_ed_visits"] = (
        features["prior_visits_ed"] + features["ed_visits_6m"]
    )
    features["total_inpatient_visits"] = features["prior_visits_inpatient"]
    features["utilization_score"] = (
        features["total_ed_visits"] * 0.3
        + features["total_inpatient_visits"] * 0.5
        + features["prior_admissions_12m"] * 0.4
    )
    features["acute_care_burden"] = (
        features["prior_visits_ed"] + features["prior_admissions_12m"]
    )

    # Age interactions
    features["age_comorbidity"] = features["age"] * features["comorbidity_index"]
    features["age_medications"] = features["age"] * features["total_medications"] / 100

    # Encode categoricals
    le_gender = LabelEncoder()
    features["gender_enc"] = le_gender.fit_transform(features["gender"])

    le_ethnicity = LabelEncoder()
    features["ethnicity_enc"] = le_ethnicity.fit_transform(features["ethnicity"])

    le_insurance = LabelEncoder()
    features["insurance_enc"] = le_insurance.fit_transform(features["insurance"])

    le_admission = LabelEncoder()
    features["admission_type_enc"] = le_admission.fit_transform(features["admission_type"])

    le_discharge = LabelEncoder()
    features["discharge_enc"] = le_discharge.fit_transform(features["discharge_disposition"])

    # Feature list
    feature_cols = [
        # Demographics
        "age", "gender_enc", "ethnicity_enc", "insurance_enc",
        # Comorbidity
        "comorbidity_index", "n_diagnoses", "comorbidity_count",
        "has_diabetes", "has_hypertension", "has_heart_failure",
        "has_ckd", "has_copd", "has_cancer", "has_psychiatric",
        # Lab values
        "glucose", "hba1c", "creatinine", "bun", "sodium", "potassium",
        "wbc", "hemoglobin", "platelets", "ldl", "hdl", "crp",
        "lab_abnormality_count", "glucose_elevated", "hba1c_elevated",
        "creatinine_elevated", "anemia", "leukocytosis",
        # Medications
        "total_medications", "med_per_diagnosis", "high_risk_med_count",
        "n_antidiabetic", "n_antihypertensive", "n_statin", "n_anticoagulant",
        "n_antidepressant", "n_antibiotic", "n_analgesic",
        "n_bronchodilator", "n_proton_pump_inhibitor", "n_diuretic",
        # Utilization
        "length_of_stay", "prior_admissions_12m", "ed_visits_6m",
        "appointment_compliance", "total_ed_visits", "total_inpatient_visits",
        "utilization_score", "acute_care_burden",
        # Admission
        "admission_type_enc", "discharge_enc",
        # Interactions
        "age_comorbidity", "age_medications",
    ]

    return features, feature_cols


# ── Neural Network Model ─────────────────────────────────────────────────────

class ReadmissionNN(nn.Module):
    """Neural network for readmission prediction."""

    def __init__(self, input_dim: int, hidden_dims: list[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def train_neural_network(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> tuple[Any, list[float]]:
    """Train neural network with early stopping."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ReadmissionNN(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    # Handle class imbalance
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    X_t = torch.FloatTensor(X_train).to(device)
    y_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
    X_v = torch.FloatTensor(X_val).to(device)
    y_v = torch.FloatTensor(y_val).unsqueeze(1).to(device)

    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    val_losses = []

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_output = model(X_v)
            val_loss = criterion(val_output, y_v).item()
            val_losses.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, val_losses


def predict_neural_network(
    model: Any, X: np.ndarray, device: torch.device = None
) -> np.ndarray:
    """Get predictions from neural network."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    X_t = torch.FloatTensor(X).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_t)).cpu().numpy().flatten()
    return probs


# ── Main Training Pipeline ──────────────────────────────────────────────────

def load_and_prepare_data(
    data_path: str, test_size: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load data and prepare train/test split."""
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records from {data_path}")

    features, feature_cols = engineer_features(df)
    X = features[feature_cols].values
    y = features["readmission_30d"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    print(f"Train: {len(X_train)} (readmit: {y_train.mean():.1%})")
    print(f"Test:  {len(X_test)} (readmit: {y_test.mean():.1%})")

    return X_train, X_test, y_train, y_test, feature_cols


def apply_smote(
    X_train: np.ndarray, y_train: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE oversampling."""
    smote = SMOTE(random_state=seed, sampling_strategy=0.8)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE: {len(X_res)} samples (readmit: {y_res.mean():.1%})")
    return X_res, y_res


def train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray
) -> CalibratedClassifierCV:
    """Train calibrated logistic regression."""
    model = LogisticRegression(
        C=0.1, max_iter=1000, class_weight="balanced", solver="lbfgs"
    )
    model = CalibratedClassifierCV(model, cv=5, method="isotonic")
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray
) -> CalibratedClassifierCV:
    """Train calibrated random forest."""
    model = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    model = CalibratedClassifierCV(model, cv=5, method="isotonic")
    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train: np.ndarray, y_train: np.ndarray
) -> xgb.XGBClassifier:
    """Train XGBoost with scale_pos_weight."""
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
        reg_lambda=1.0, scale_pos_weight=scale_pos_weight,
        random_state=42, eval_metric="logloss",
        use_label_encoder=False
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: Any, X_test: np.ndarray, y_test: np.ndarray, name: str
) -> dict:
    """Evaluate model and return metrics."""
    if isinstance(model, nn.Module):
        y_prob = predict_neural_network(model, X_test)
    else:
        y_prob = model.predict_proba(X_test)[:, 1]

    y_pred = (y_prob >= 0.5).astype(int)

    auroc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    brier = brier_score_loss(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{name}:")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  F1:    {f1:.4f}")
    print(f"  Brier: {brier:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    return {
        "name": name,
        "auroc": auroc,
        "f1": f1,
        "brier": brier,
        "confusion_matrix": cm.tolist(),
    }


def main(data_path: str = "data/ehr_data.csv", output_dir: str = "models"):
    """Main training pipeline."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load data
    X_train, X_test, y_train, y_test, feature_cols = load_and_prepare_data(
        data_path
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, Path(output_dir) / "scaler.joblib")
    joblib.dump(feature_cols, Path(output_dir) / "feature_cols.joblib")

    results = []

    # ── Models WITHOUT SMOTE ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("MODELS WITHOUT SMOTE")
    print("=" * 60)

    # Logistic Regression
    lr_model = train_logistic_regression(X_train_scaled, y_train)
    lr_metrics = evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression (No SMOTE)")
    results.append(lr_metrics)
    joblib.dump(lr_model, Path(output_dir) / "logistic_regression.joblib")

    # Random Forest
    rf_model = train_random_forest(X_train_scaled, y_train)
    rf_metrics = evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest (No SMOTE)")
    results.append(rf_metrics)
    joblib.dump(rf_model, Path(output_dir) / "random_forest.joblib")

    # XGBoost
    xgb_model = train_xgboost(X_train_scaled, y_train)
    xgb_metrics = evaluate_model(xgb_model, X_test_scaled, y_test, "XGBoost (No SMOTE)")
    results.append(xgb_metrics)
    joblib.dump(xgb_model, Path(output_dir) / "xgboost.joblib")

    # Neural Network
    input_dim = X_train_scaled.shape[1]
    nn_model, val_losses = train_neural_network(
        X_train_scaled, y_train, X_test_scaled, y_test, input_dim
    )
    nn_metrics = evaluate_model(nn_model, X_test_scaled, y_test, "Neural Network (No SMOTE)")
    results.append(nn_metrics)
    torch.save(nn_model.state_dict(), Path(output_dir) / "neural_network.pt")

    # ── Models WITH SMOTE ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("MODELS WITH SMOTE")
    print("=" * 60)

    X_train_smote, y_train_smote = apply_smote(X_train_scaled, y_train)

    # Logistic Regression + SMOTE
    lr_smote = train_logistic_regression(X_train_smote, y_train_smote)
    lr_smote_metrics = evaluate_model(lr_smote, X_test_scaled, y_test, "Logistic Regression (SMOTE)")
    results.append(lr_smote_metrics)
    joblib.dump(lr_smote, Path(output_dir) / "logistic_regression_smote.joblib")

    # Random Forest + SMOTE
    rf_smote = train_random_forest(X_train_smote, y_train_smote)
    rf_smote_metrics = evaluate_model(rf_smote, X_test_scaled, y_test, "Random Forest (SMOTE)")
    results.append(rf_smote_metrics)
    joblib.dump(rf_smote, Path(output_dir) / "random_forest_smote.joblib")

    # XGBoost + SMOTE
    xgb_smote = train_xgboost(X_train_smote, y_train_smote)
    xgb_smote_metrics = evaluate_model(xgb_smote, X_test_scaled, y_test, "XGBoost (SMOTE)")
    results.append(xgb_smote_metrics)
    joblib.dump(xgb_smote, Path(output_dir) / "xgboost_smote.joblib")

    # Neural Network + SMOTE
    nn_smote, val_losses_smote = train_neural_network(
        X_train_smote, y_train_smote, X_test_scaled, y_test, input_dim
    )
    nn_smote_metrics = evaluate_model(nn_smote, X_test_scaled, y_test, "Neural Network (SMOTE)")
    results.append(nn_smote_metrics)
    torch.save(nn_smote.state_dict(), Path(output_dir) / "neural_network_smote.pt")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)

    summary_df = pd.DataFrame(results)
    summary_df = summary_df[["name", "auroc", "f1", "brier"]]
    summary_df.columns = ["Model", "AUROC", "F1", "Brier Score"]
    print(summary_df.to_string(index=False))

    summary_df.to_csv(Path(output_dir) / "model_comparison.csv", index=False)

    with open(Path(output_dir) / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nModels saved to {output_dir}/")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train readmission prediction models"
    )
    parser.add_argument(
        "--data", type=str, default="data/ehr_data.csv", help="Input data path"
    )
    parser.add_argument(
        "--output", type=str, default="models", help="Output directory"
    )
    args = parser.parse_args()
    main(args.data, args.output)
