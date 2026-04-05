from __future__ import annotations
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from config import RAW_DATA_PATH, MODEL_DIR, READMISSION_MODEL_PATH, COST_MODEL_PATH, METRICS_PATH
from data_quality import clean_dataset, validate_dataset
from feature_engineering import build_features, split_targets
from utils import ensure_dirs, save_json

def main() -> None:
    # Starting with tree-based baselines here because they are fast to train
    # and easy to inspect before trying anything heavier.
    ensure_dirs(MODEL_DIR)

    df = pd.read_csv(RAW_DATA_PATH)
    df = clean_dataset(df)
    quality = validate_dataset(df)

    X = build_features(df)
    y_readmission, y_cost = split_targets(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_readmission, test_size=0.2, random_state=42, stratify=y_readmission
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    prob = clf.predict_proba(X_test)[:, 1]
    pred = clf.predict(X_test)

    reg_X_train, reg_X_test, reg_y_train, reg_y_test = train_test_split(
        X, y_cost, test_size=0.2, random_state=42
    )

    reg = RandomForestRegressor(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    reg.fit(reg_X_train, reg_y_train)
    reg_pred = reg.predict(reg_X_test)

    metrics = {
        "data_quality": quality,
        "readmission_model": {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        },
        "cost_model": {
            "mae": round(float(mean_absolute_error(reg_y_test, reg_pred)), 2),
            "r2": round(float(r2_score(reg_y_test, reg_pred)), 4),
        },
        "feature_columns": list(X.columns),
    }

    joblib.dump(clf, READMISSION_MODEL_PATH)
    joblib.dump(reg, COST_MODEL_PATH)
    save_json(METRICS_PATH, metrics)

    print("Training complete.")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
