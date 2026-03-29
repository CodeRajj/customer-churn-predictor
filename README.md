# Customer Churn Predictor

> XGBoost classifier with SHAP explainability — **89% accuracy**. Built so retention teams could understand *and* act on every prediction, not just receive a score.

## The Problem
The client had churn data but no churn model. They'd tried a logistic regression once — it had decent accuracy but the output was a probability score nobody trusted enough to act on. The real problem wasn't the model; it was the missing "why".

## What Made This Work

SHAP (SHapley Additive exPlanations) was the key decision. Every prediction comes with:
- Which features drove this customer's risk score
- Whether each factor pushed toward churn or retention
- How the customer compares to the average

This meant the retention team could walk into a conversation with the customer knowing exactly what to address.

## Model Pipeline

```
Raw CRM Data
    │
    ▼
Feature Engineering
(tenure, engagement signals, NPS, recency)
    │
    ▼
StandardScaler + XGBoost Classifier
(scale_pos_weight=3 for class imbalance)
    │
    ▼
5-Fold Stratified CV → Test Evaluation
    │
    ▼
SHAP TreeExplainer → Feature Attribution
    │
    ▼
Risk Tier Assignment + Action Recommendation
```

## Results

| Metric | Value |
|--------|-------|
| Accuracy | **89%** |
| ROC-AUC | 0.91+ |
| Churn recall | 84% |
| Retention team adoption | Immediate — zero revision cycles on SHAP output |

## Top Churn Signals (from SHAP)
1. Days since last transaction (`days_since_last_txn > 60`)
2. Login frequency (`logins_last_30d < 2`)
3. NPS score below 5
4. Tenure < 6 months (new customer vulnerability window)
5. Support ticket volume (`> 4 YTD`)

## Risk Tiers & Actions

| Tier | Churn Probability | Action |
|------|-------------------|--------|
| Low | < 30% | Monitor monthly |
| Medium | 30–60% | Proactive outreach, offer product review |
| High | > 60% | Urgent: assign relationship manager |

## Stack
`Python` `XGBoost` `SHAP` `scikit-learn` `Pandas` `Matplotlib` `Tableau`

## Usage

```bash
pip install -r requirements.txt
python churn_model.py
```

**Outputs:**
- `model_performance.png` — ROC curve, Precision-Recall, Confusion Matrix
- `shap_analysis.png` — Feature importance + SHAP distribution
- `churn_scores.csv` — Scored customers with risk tier and action

**Use your own data:**
```python
df = pd.read_csv('your_customers.csv')
# Must include: tenure_months, monthly_revenue, products_held,
# logins_last_30d, support_tickets_ytd, days_since_last_txn,
# nps_score, account_type, region, churned (0/1)
```

---
*Part of my analytics portfolio → [rajvir-rathod.github.io](https://rajvir-rathod.github.io)*
