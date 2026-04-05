# Project Notes

I started this project as practice to make myself build something a little more complete than a notebook-only workflow.

## Why I kept it this way
I did not want to over-engineer the first version. The goal was:
- readable code
- one clear data generation step
- one training script
- a small dashboard
- a basic API for testing predictions

## Things that are rough on purpose
- model selection is simple right now
- the dashboard is intentionally lightweight
- there is no orchestration layer yet
- no heavy packaging setup yet

## If I keep working on it
I would probably:
1. add tests around the feature engineering
2. compare multiple model families
3. add filtering by payer and specialty in the dashboard
4. move toward a more Databricks-style notebook + pipeline version
