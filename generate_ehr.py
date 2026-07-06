"""
Generate Synthetic Electronic Health Record Data
Author: Jeffrey Appiagyei (boakyejeff)
GitHub: https://github.com/boakyejeff

Generates 10,000 synthetic patient records with realistic clinical distributions
for 30-day hospital readmission prediction.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse


# ICD-10 Code Mappings
ICD_DIAGNOSES = {
    "E11": {"name": "Type 2 Diabetes", "weight": 0.15, "readmit_risk": 1.3},
    "I10": {"name": "Essential Hypertension", "weight": 0.25, "readmit_risk": 1.2},
    "I25": {"name": "Chronic Ischemic Heart Disease", "weight": 0.12, "readmit_risk": 1.5},
    "J44": {"name": "Chronic Obstructive Pulmonary Disease", "weight": 0.10, "readmit_risk": 1.6},
    "N18": {"name": "Chronic Kidney Disease", "weight": 0.08, "readmit_risk": 1.7},
    "F32": {"name": "Major Depressive Disorder", "weight": 0.07, "readmit_risk": 1.4},
    "K21": {"name": "Gastroesophageal Reflux Disease", "weight": 0.09, "readmit_risk": 1.1},
    "M54": {"name": "Low Back Pain", "weight": 0.06, "readmit_risk": 1.0},
    "J18": {"name": "Pneumonia", "weight": 0.05, "readmit_risk": 1.8},
    "I50": {"name": "Heart Failure", "weight": 0.04, "readmit_risk": 2.0},
    "C34": {"name": "Lung Cancer", "weight": 0.02, "readmit_risk": 2.2},
    "G40": {"name": "Epilepsy", "weight": 0.03, "readmit_risk": 1.5},
    "A09": {"name": "Infectious Gastroenteritis", "weight": 0.04, "readmit_risk": 1.3},
    "J06": {"name": "Acute Upper Respiratory Infection", "weight": 0.05, "readmit_risk": 1.1},
    "L03": {"name": "Cellulitis", "weight": 0.03, "readmit_risk": 1.2},
}

MEDICATION_CATEGORIES = {
    "antidiabetic": {"count": 5, "risk_modifier": 1.15},
    "antihypertensive": {"count": 8, "risk_modifier": 1.10},
    "statin": {"count": 4, "risk_modifier": 1.05},
    "anticoagulant": {"count": 3, "risk_modifier": 1.20},
    "antidepressant": {"count": 6, "risk_modifier": 1.10},
    "antibiotic": {"count": 7, "risk_modifier": 1.08},
    "analgesic": {"count": 5, "risk_modifier": 1.12},
    "bronchodilator": {"count": 3, "risk_modifier": 1.15},
    "proton_pump_inhibitor": {"count": 4, "risk_modifier": 1.05},
    "diuretic": {"count": 4, "risk_modifier": 1.10},
}

ETHNICITIES = ["White", "Black", "Hispanic", "Asian", "Other"]
INSURANCE_TYPES = ["Medicare", "Medicaid", "Private", "Self-Pay", "VA"]
ADMISSION_TYPES = ["Emergency", "Urgent", "Elective", "Newborn"]
DISCHARGE_DISPOSITIONS = [
    "Home", "SNF", "Rehab", "Home Health", "Transfer", "AMA", "Expired"
]


def generate_demographics(n_patients: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate patient demographic data."""
    age = rng.normal(loc=62, scale=15, size=n_patients).clip(18, 95).astype(int)
    gender = rng.choice(["M", "F"], size=n_patients, p=[0.48, 0.52])
    ethnicity = rng.choice(
        ETHNICITIES, size=n_patients, p=[0.55, 0.18, 0.15, 0.08, 0.04]
    )
    insurance = rng.choice(
        INSURANCE_TYPES, size=n_patients, p=[0.45, 0.20, 0.25, 0.05, 0.05]
    )

    return pd.DataFrame({
        "patient_id": range(1, n_patients + 1),
        "age": age,
        "gender": gender,
        "ethnicity": ethnicity,
        "insurance": insurance,
    })


def generate_diagnoses(
    n_patients: int, rng: np.random.Generator
) -> list[list[str]]:
    """Generate diagnoses for each patient."""
    icd_codes = list(ICD_DIAGNOSES.keys())
    raw_weights = [ICD_DIAGNOSES[c]["weight"] for c in icd_codes]
    weights = [w / sum(raw_weights) for w in raw_weights]

    all_diagnoses = []
    for _ in range(n_patients):
        n_dx = rng.poisson(lam=3) + 1
        n_dx = min(n_dx, 10)
        dx = rng.choice(icd_codes, size=n_dx, replace=False, p=weights).tolist()
        all_diagnoses.append(dx)

    return all_diagnoses


def generate_lab_values(
    n_patients: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate laboratory values with clinical distributions."""
    glucose = rng.normal(loc=120, scale=40, size=n_patients).clip(60, 400)
    hba1c = rng.normal(loc=7.5, scale=1.8, size=n_patients).clip(4.0, 14.0)
    creatinine = rng.normal(loc=1.2, scale=0.5, size=n_patients).clip(0.3, 8.0)
    bun = rng.normal(loc=20, scale=8, size=n_patients).clip(5, 100)
    sodium = rng.normal(loc=140, scale=4, size=n_patients).clip(125, 155)
    potassium = rng.normal(loc=4.2, scale=0.5, size=n_patients).clip(3.0, 6.5)
    wbc = rng.normal(loc=8.0, scale=3.0, size=n_patients).clip(1.0, 30.0)
    hemoglobin = rng.normal(loc=12.5, scale=2.0, size=n_patients).clip(6.0, 18.0)
    platelets = rng.normal(loc=250, scale=80, size=n_patients).clip(50, 600)
    ldl = rng.normal(loc=120, scale=35, size=n_patients).clip(40, 300)
    hdl = rng.normal(loc=50, scale=15, size=n_patients).clip(20, 100)
    crp = rng.lognormal(mean=1.5, sigma=0.8, size=n_patients).clip(0.1, 50)

    return pd.DataFrame({
        "glucose": np.round(glucose, 1),
        "hba1c": np.round(hba1c, 1),
        "creatinine": np.round(creatinine, 2),
        "bun": np.round(bun, 1),
        "sodium": np.round(sodium, 1),
        "potassium": np.round(potassium, 2),
        "wbc": np.round(wbc, 1),
        "hemoglobin": np.round(hemoglobin, 1),
        "platelets": np.round(platelets, 0).astype(int),
        "ldl": np.round(ldl, 1),
        "hdl": np.round(hdl, 1),
        "crp": np.round(crp, 2),
    })


def generate_medications(
    n_patients: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate medication data."""
    med_data = {}
    for category, info in MEDICATION_CATEGORIES.items():
        counts = rng.poisson(lam=1.2, size=n_patients).clip(0, info["count"])
        med_data[f"n_{category}"] = counts

    med_df = pd.DataFrame(med_data)
    med_df["total_medications"] = med_df.sum(axis=1)

    return med_df


def generate_utilization(
    n_patients: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate healthcare utilization features."""
    prior_visits_ed = rng.poisson(lam=1.5, size=n_patients).clip(0, 15)
    prior_visits_inpatient = rng.poisson(lam=0.8, size=n_patients).clip(0, 10)
    prior_visits_outpatient = rng.poisson(lam=4.0, size=n_patients).clip(0, 30)
    length_of_stay = rng.exponential(scale=4, size=n_patients).clip(1, 30).astype(int)
    prior_admissions_12m = rng.poisson(lam=1.2, size=n_patients).clip(0, 8)
    ed_visits_6m = rng.poisson(lam=0.8, size=n_patients).clip(0, 10)
    appointment_compliance = rng.beta(a=3, b=2, size=n_patients)

    admission_type = rng.choice(
        ADMISSION_TYPES, size=n_patients, p=[0.45, 0.20, 0.25, 0.10]
    )
    discharge_disp = rng.choice(
        DISCHARGE_DISPOSITIONS,
        size=n_patients,
        p=[0.60, 0.10, 0.08, 0.10, 0.05, 0.05, 0.02],
    )

    return pd.DataFrame({
        "prior_visits_ed": prior_visits_ed,
        "prior_visits_inpatient": prior_visits_inpatient,
        "prior_visits_outpatient": prior_visits_outpatient,
        "length_of_stay": length_of_stay,
        "prior_admissions_12m": prior_admissions_12m,
        "ed_visits_6m": ed_visits_6m,
        "appointment_compliance": np.round(appointment_compliance, 3),
        "admission_type": admission_type,
        "discharge_disposition": discharge_disp,
    })


def compute_comorbidity_index(diagnoses_list: list[list[str]]) -> np.ndarray:
    """Compute simplified Charlson-like comorbidity index."""
    risk_map = {code: info["readmit_risk"] for code, info in ICD_DIAGNOSES.items()}
    indices = []
    for dx_list in diagnoses_list:
        score = sum(risk_map.get(dx, 1.0) for dx in dx_list) / len(dx_list)
        indices.append(round(score, 3))
    return np.array(indices)


def generate_readmission_target(
    n_patients: int,
    comorbidity_index: np.ndarray,
    demographics: pd.DataFrame,
    utilization: pd.DataFrame,
    medications: pd.DataFrame,
    rng: np.random.Generator,
    target_rate: float = 0.25,
) -> np.ndarray:
    """Generate readmission target with clinical risk factors."""
    base_logit = np.log(target_rate / (1 - target_rate))

    age_effect = (demographics["age"].values - 62) * 0.015
    comorbidity_effect = (comorbidity_index - 1.0) * 0.8
    utilization_effect = (
        utilization["prior_admissions_12m"].values * 0.12
        + utilization["ed_visits_6m"].values * 0.08
        + utilization["length_of_stay"].values * 0.02
    )
    medication_effect = (
        (medications["total_medications"].values - 5) * 0.03
        + medications["n_anticoagulant"].values * 0.15
        + medications["n_bronchodilator"].values * 0.12
    )
    compliance_effect = (
        -utilization["appointment_compliance"].values * 0.5
    )

    logit = (
        base_logit
        + age_effect
        + comorbidity_effect
        + utilization_effect
        + medication_effect
        + compliance_effect
        + rng.normal(0, 0.3, n_patients)
    )

    prob = 1 / (1 + np.exp(-logit))
    readmission = rng.binomial(1, prob)

    actual_rate = readmission.mean()
    print(f"Target readmission rate: {target_rate:.1%}")
    print(f"Actual readmission rate: {actual_rate:.1%}")

    return readmission


def main(n_patients: int = 10000, seed: int = 42, output_dir: str = "data"):
    """Main data generation pipeline."""
    rng = np.random.default_rng(seed)

    print(f"Generating {n_patients} synthetic patient records...")

    demographics = generate_demographics(n_patients, rng)
    diagnoses = generate_diagnoses(n_patients, rng)
    labs = generate_lab_values(n_patients, rng)
    meds = generate_medications(n_patients, rng)
    util = generate_utilization(n_patients, rng)

    comorbidity_index = compute_comorbidity_index(diagnoses)

    readmission = generate_readmission_target(
        n_patients, comorbidity_index, demographics, util, meds, rng
    )

    df = pd.concat([demographics, labs, meds, util], axis=1)
    df["comorbidity_index"] = comorbidity_index
    df["n_diagnoses"] = [len(dx) for dx in diagnoses]
    df["primary_diagnosis"] = [dx[0] for dx in diagnoses]
    df["readmission_30d"] = readmission

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / "ehr_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} records to {output_path}")

    print(f"\nDataset Summary:")
    print(f"  Patients: {len(df)}")
    print(f"  Features: {df.shape[1] - 2}")
    print(f"  Readmission rate: {df['readmission_30d'].mean():.1%}")
    print(f"  Mean age: {df['age'].mean():.1f}")
    print(f"  Mean comorbidity index: {df['comorbidity_index'].mean():.3f}")
    print(f"  Mean medications: {df['total_medications'].mean():.1f}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic EHR data for readmission prediction"
    )
    parser.add_argument(
        "--n-patients", type=int, default=10000, help="Number of patients"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir", type=str, default="data", help="Output directory"
    )
    args = parser.parse_args()
    main(args.n_patients, args.seed, args.output_dir)
