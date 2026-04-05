from __future__ import annotations
import pandas as pd

FEATURE_COLUMNS = [
    "age",
    "ambulatory_visits_last_12m",
    "prior_admissions_last_12m",
    "chronic_conditions",
    "length_of_stay_days",
    "lab_abnormality_score",
    "missed_followups_last_6m",
    "is_high_risk_specialty",
    "gender_F",
    "gender_M",
    "payer_type_Commercial",
    "payer_type_Medicaid",
    "payer_type_Medicare",
    "specialty_Cardiology",
    "specialty_Endocrinology",
    "specialty_Family Medicine",
    "specialty_Internal Medicine",
    "specialty_Orthopedics",
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_high_risk_specialty"] = df["specialty"].isin(
        ["Cardiology", "Internal Medicine", "Endocrinology"]
    ).astype(int)

    encoded = pd.get_dummies(
        df,
        columns=["gender", "payer_type", "specialty"],
        drop_first=False,
        dtype=int,
    )

    for col in FEATURE_COLUMNS:
        if col not in encoded.columns:
            encoded[col] = 0

    return encoded[FEATURE_COLUMNS]

def split_targets(df: pd.DataFrame):
    y_readmission = df["readmitted_30d"].astype(int)
    y_cost = df["total_cost"].astype(float)
    return y_readmission, y_cost
