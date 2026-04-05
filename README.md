# Healthcare Analytics Platform

This is a personal practice project I built to get more hands-on with healthcare-style analytics workflows. I wanted something that combined a few things in one place: data cleaning, basic feature engineering, a couple of predictive models, simple reporting, and a lightweight dashboard/API layer to test ideas end to end.

The dataset in this repo is synthetic, but the workflow is meant to feel closer to a realistic analytics task than a toy notebook. I used ambulatory-style encounter data, physician group information, utilization history, and cost/outcome fields to explore a few practical questions.

## What I was trying to learn
- how to organize a small analytics project beyond a single notebook
- how to clean and validate messy tabular data
- how to build repeatable feature engineering steps
- how to compare classification and regression outputs in one workflow
- how to expose model results through a dashboard and an API
- how to write a few SQL queries alongside the Python workflow

## Questions I explored
- Which patients look more likely to be readmitted within 30 days?
- Which specialties and physician groups show higher average cost?
- How do prior admissions, chronic conditions, and missed follow-ups affect outcomes?
- What would a simple recurring reporting workflow look like for this kind of data?

## Project structure
```text
healthcare-analytics-platform/
├── api/
├── dashboard/
├── data/
├── models/
├── notebooks/
├── reports/
├── sql/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## Notes
- The data is synthetic and safe for a public repo.
- I kept the first version intentionally simple so I could understand every step.
- There are still a few things I want to improve later, especially around model comparison and dashboard filtering.

## How to run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/data_generation.py
python src/train_models.py
streamlit run dashboard/app.py
```

For the API:
```bash
uvicorn api.main:app --reload
```

## Current outputs
- synthetic encounter-level dataset
- specialty and physician-group summary table
- readmission risk model
- cost prediction model
- Streamlit dashboard
- FastAPI scoring endpoint

## Future improvements
- add better model comparison
- include more time-based trend views
- test a gradient boosting model against the current baseline
- add more validation around category drift
- maybe rewrite some of the preprocessing into a cleaner pipeline class
