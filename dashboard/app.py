from __future__ import annotations
from pathlib import Path
import sys
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from config import RAW_DATA_PATH, SUMMARY_DATA_PATH, METRICS_PATH

st.set_page_config(page_title="Healthcare Analytics Dashboard", layout="wide")
st.title("Healthcare Analytics Playground")
st.caption("A small personal project for exploring synthetic ambulatory and physician data")

if not RAW_DATA_PATH.exists():
    st.error("Dataset not found. Run python src/data_generation.py first.")
    st.stop()

df = pd.read_csv(RAW_DATA_PATH)
summary = pd.read_csv(SUMMARY_DATA_PATH) if SUMMARY_DATA_PATH.exists() else None
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None

col1, col2, col3, col4 = st.columns(4)
col1.metric("Encounters", f"{len(df):,}")
col2.metric("Avg Cost", f"${df['total_cost'].mean():,.0f}")
col3.metric("Readmission Rate", f"{df['readmitted_30d'].mean() * 100:.1f}%")
col4.metric("Avg Ambulatory Visits", f"{df['ambulatory_visits_last_12m'].mean():.1f}")

st.subheader("Clinical and Operational Insights")
left, right = st.columns(2)

with left:
    st.write("Readmission rate by specialty")
    specialty_rates = df.groupby("specialty")["readmitted_30d"].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    specialty_rates.plot(kind="bar", ax=ax)
    ax.set_ylabel("Readmission Rate (%)")
    ax.set_xlabel("Specialty")
    st.pyplot(fig)

with right:
    st.write("Average cost by physician group")
    cost_by_group = df.groupby("physician_group")["total_cost"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    cost_by_group.plot(kind="bar", ax=ax)
    ax.set_ylabel("Average Cost")
    ax.set_xlabel("Physician Group")
    st.pyplot(fig)

st.subheader("Encounter Summary")
st.dataframe(summary if summary is not None else df.head(20), use_container_width=True)

if metrics:
    st.subheader("Model Performance")
    st.json(metrics)
else:
    st.info("Model metrics not available yet. Run python src/train_models.py to generate them.")
