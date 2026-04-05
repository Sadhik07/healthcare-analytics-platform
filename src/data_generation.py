from __future__ import annotations
"""
Generate a synthetic healthcare-style dataset for experimentation.
I kept this synthetic so the repo can stay public.
"""
import numpy as np
import pandas as pd

from config import DATA_DIR, RAW_DATA_PATH, SUMMARY_DATA_PATH
from reporting import build_summary_table
from utils import ensure_dirs

def generate_data(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    specialties = np.array([
        "Cardiology",
        "Internal Medicine",
        "Family Medicine",
        "Endocrinology",
        "Orthopedics",
    ])
    physician_groups = np.array(["North Care", "Prime Health", "Unity Physicians", "Metro Clinics"])
    genders = np.array(["F", "M"])
    payer_types = np.array(["Commercial", "Medicare", "Medicaid"])

    age = rng.integers(18, 90, size=n)
    ambulatory_visits = rng.poisson(4, size=n)
    prior_admissions = rng.poisson(1.0, size=n)
    chronic_conditions = rng.poisson(2.0, size=n)
    length_of_stay = np.maximum(0, np.round(rng.normal(2.3, 1.8, size=n))).astype(int)
    lab_abnormality_score = np.clip(rng.normal(50, 18, size=n), 0, 100).round(1)
    missed_followups = rng.poisson(1.2, size=n)

    specialty = rng.choice(specialties, size=n, p=[0.2, 0.24, 0.24, 0.12, 0.20])
    physician_group = rng.choice(physician_groups, size=n)
    gender = rng.choice(genders, size=n)
    payer_type = rng.choice(payer_types, size=n, p=[0.45, 0.35, 0.20])

    specialty_cost_boost = pd.Series(specialty).map({
        "Cardiology": 1800,
        "Internal Medicine": 1200,
        "Family Medicine": 700,
        "Endocrinology": 1300,
        "Orthopedics": 2200,
    }).to_numpy()

    base_cost = (
        300
        + age * 18
        + ambulatory_visits * 90
        + prior_admissions * 700
        + chronic_conditions * 380
        + length_of_stay * 550
        + specialty_cost_boost
        + lab_abnormality_score * 12
        + missed_followups * 160
        + rng.normal(0, 400, size=n)
    )
    total_cost = np.clip(base_cost, 250, None).round(2)

    logits = (
        -4.0
        + age * 0.015
        + prior_admissions * 0.55
        + chronic_conditions * 0.28
        + length_of_stay * 0.18
        + (lab_abnormality_score / 100) * 1.2
        + missed_followups * 0.22
        + np.isin(specialty, ["Cardiology", "Internal Medicine", "Endocrinology"]) * 0.35
    )
    probs = 1 / (1 + np.exp(-logits))
    readmitted_30d = rng.binomial(1, np.clip(probs, 0, 1), size=n)

    df = pd.DataFrame({
        "patient_id": [f"P{100000+i}" for i in range(n)],
        "age": age,
        "gender": gender,
        "specialty": specialty,
        "physician_group": physician_group,
        "payer_type": payer_type,
        "ambulatory_visits_last_12m": ambulatory_visits,
        "prior_admissions_last_12m": prior_admissions,
        "chronic_conditions": chronic_conditions,
        "length_of_stay_days": length_of_stay,
        "lab_abnormality_score": lab_abnormality_score,
        "missed_followups_last_6m": missed_followups,
        "total_cost": total_cost,
        "readmitted_30d": readmitted_30d,
    })

    return df

def main() -> None:
    ensure_dirs(DATA_DIR)
    df = generate_data()
    df.to_csv(RAW_DATA_PATH, index=False)

    summary = build_summary_table(df)
    summary.to_csv(SUMMARY_DATA_PATH, index=False)

    print(f"Saved raw data to: {RAW_DATA_PATH}")
    print(f"Saved summary data to: {SUMMARY_DATA_PATH}")
    print(df.head())

if __name__ == "__main__":
    main()
