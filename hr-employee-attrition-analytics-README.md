# 👥 HR Employee Attrition Analytics

Predicting which employees are at risk of leaving, using the IBM HR Analytics dataset, so HR can intervene proactively rather than reactively.

**Suggested repo name:** `hr-employee-attrition-analytics`

## Overview

Employee turnover is expensive — recruiting, onboarding, and lost productivity add up fast. This project analyzes IBM's HR Analytics Employee Attrition dataset to understand *why* employees leave, and builds a classifier that flags at-risk employees from job, compensation, and satisfaction data.

## Dataset

- **Source:** IBM HR Analytics Employee Attrition & Performance dataset (mirrored on GitHub)
- **Size:** 1,470 employees, 35 attributes (after dropping constant columns and employee ID)
- **Target:** `Attrition` (Yes/No) — imbalanced, ~16% Yes
- **Key features:** `OverTime`, `MonthlyIncome`, `Age`, `JobSatisfaction`, `YearsAtCompany`, `Department`, `WorkLifeBalance`

## Repository Structure

```
hr-employee-attrition-analytics/
├── README.md
├── requirements.txt
└── notebooks/
    └── 06_HR_Attrition_Analytics.ipynb
```

## Getting Started

```bash
git clone https://github.com/<your-username>/hr-employee-attrition-analytics.git
cd hr-employee-attrition-analytics
pip install -r requirements.txt
jupyter notebook notebooks/06_HR_Attrition_Analytics.ipynb
```

**requirements.txt**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
jupyter
```

## Methodology

1. **EDA** — attrition rate by overtime, age, income, job satisfaction, tenure, and department.
2. **Preprocessing** — dropped constant columns (`EmployeeCount`, `StandardHours`, etc.) and the `EmployeeNumber` ID; `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) in a `Pipeline`.
3. **Model comparison** — Logistic Regression, Random Forest, Gradient Boosting, XGBoost with `class_weight='balanced'`/imbalance handling, compared via 5-fold stratified CV (F1).
4. **Tuning** — `GridSearchCV` over XGBoost including `scale_pos_weight` to address the ~16%/84% class imbalance.
5. **Evaluation** — F1, ROC-AUC, confusion matrix, feature importance.

## Results

| Metric | Value |
|---|---|
| Final model | **XGBoost** (tuned, scale_pos_weight≈5.19) |
| CV F1 | 0.532 |
| **Test ROC-AUC** | **0.769** |

**Top features:** overtime, monthly income, age, and years at the company.

## Key Insights

- Employees working overtime leave at a much higher rate — a strong, actionable signal.
- Younger employees and those with lower income / shorter tenure show a classic "early-tenure flight risk" profile.
- Low job satisfaction correlates clearly with higher attrition, beyond what demographics alone explain.

## Future Work

- Turn this into a monthly-refreshed per-employee risk score.
- Validate that interventions (workload changes, comp adjustments) actually reduce predicted risk.
- Audit for protected-attribute bias before any operational use.

## Data Source & License

IBM HR Analytics Employee Attrition & Performance dataset, originally published by IBM/Kaggle for educational use.

## License

MIT
