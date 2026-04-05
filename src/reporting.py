from __future__ import annotations
import pandas as pd

def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["specialty", "physician_group"], dropna=False)
        .agg(
            encounters=("patient_id", "count"),
            avg_cost=("total_cost", "mean"),
            readmission_rate=("readmitted_30d", "mean"),
            avg_los=("length_of_stay_days", "mean"),
            avg_ambulatory_visits=("ambulatory_visits_last_12m", "mean"),
        )
        .reset_index()
    )
    grouped["readmission_rate"] = grouped["readmission_rate"] * 100
    return grouped.sort_values(["readmission_rate", "avg_cost"], ascending=[False, False])

def create_business_insights(df: pd.DataFrame) -> list[str]:
    overall_readmit = df["readmitted_30d"].mean() * 100
    avg_cost = df["total_cost"].mean()
    high_risk = df[df["prior_admissions_last_12m"] >= 2]["readmitted_30d"].mean() * 100
    missed_followup = df[df["missed_followups_last_6m"] >= 2]["readmitted_30d"].mean() * 100

    return [
        f"Overall 30-day readmission rate: {overall_readmit:.1f}%",
        f"Average encounter cost: ${avg_cost:,.2f}",
        f"Readmission rate for patients with 2+ prior admissions: {high_risk:.1f}%",
        f"Readmission rate for patients with 2+ missed follow-ups: {missed_followup:.1f}%",
    ]
