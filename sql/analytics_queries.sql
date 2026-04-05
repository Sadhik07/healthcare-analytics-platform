-- Average cost and readmission rate by specialty
SELECT
    specialty,
    COUNT(*) AS encounters,
    AVG(total_cost) AS avg_cost,
    AVG(readmitted_30d) * 100 AS readmission_rate_pct
FROM ambulatory_visits
GROUP BY specialty
ORDER BY readmission_rate_pct DESC;

-- Physician group performance
SELECT
    physician_group,
    COUNT(*) AS encounters,
    AVG(total_cost) AS avg_cost,
    AVG(length_of_stay_days) AS avg_los,
    AVG(readmitted_30d) * 100 AS readmission_rate_pct
FROM ambulatory_visits
GROUP BY physician_group
ORDER BY avg_cost DESC;

-- High-risk patient slice
SELECT
    patient_id,
    age,
    specialty,
    prior_admissions_last_12m,
    chronic_conditions,
    total_cost,
    readmitted_30d
FROM ambulatory_visits
WHERE prior_admissions_last_12m >= 2
  AND chronic_conditions >= 3
ORDER BY total_cost DESC;
