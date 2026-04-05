from __future__ import annotations
import pandas as pd

def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def validate_dataset(df: pd.DataFrame) -> dict:
    required_columns = {
        "patient_id",
        "age",
        "gender",
        "specialty",
        "ambulatory_visits_last_12m",
        "prior_admissions_last_12m",
        "chronic_conditions",
        "length_of_stay_days",
        "total_cost",
        "readmitted_30d",
    }
    missing = sorted(list(required_columns - set(df.columns)))
    checks = {
        "row_count": int(len(df)),
        "missing_required_columns": missing,
        "null_counts": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_cost_rows": int((df["total_cost"] < 0).sum()) if "total_cost" in df.columns else None,
    }
    return checks

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_column_names(df)
    df = df.drop_duplicates().copy()

    numeric_fill = {
        "age": df["age"].median(),
        "ambulatory_visits_last_12m": 0,
        "prior_admissions_last_12m": 0,
        "chronic_conditions": 0,
        "length_of_stay_days": 0,
        "total_cost": df["total_cost"].median(),
    }

    for col, value in numeric_fill.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)

    categorical_fill = {
        "gender": "Unknown",
        "specialty": "Unknown",
        "payer_type": "Unknown",
        "physician_group": "Unknown",
    }

    for col, value in categorical_fill.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)

    if "total_cost" in df.columns:
        df["total_cost"] = df["total_cost"].clip(lower=0)

    return df
