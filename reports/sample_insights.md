# Working notes

A few patterns stood out while I was testing the synthetic data:

1. Patients with multiple prior admissions usually ended up with noticeably higher readmission rates in the generated data.
2. Missed follow-ups also seemed to move in the same direction as readmission risk, which makes them useful as an operational feature.
3. Cardiology and Orthopedics tended to have higher cost profiles than Family Medicine in the synthetic sample.
4. Physician-group summaries were useful for getting a quick operational view before going into patient-level analysis.
5. The dashboard is still basic, but it helps check whether the model outputs line up with the aggregated trends.

## Next things I want to try
- compare baseline models with boosting methods
- add a few better visualizations
- inspect feature importance more carefully
- make the API return a simple risk band instead of only raw probability
