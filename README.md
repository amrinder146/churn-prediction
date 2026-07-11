# E-Commerce Customer Churn Prediction

An end-to-end churn model built in Python, taking a 10,000-customer dataset from raw CSV through to a model good enough to actually act on — plus a Power BI layer for the business side.

## The problem

10.21% of customers in the dataset had churned. That's a heavy class imbalance, and it's exactly the kind of thing that makes a model look good on paper while being useless in practice. My first Random Forest run hit 88.2% accuracy but only caught 12.8% of actual churners — it was basically just predicting "retained" for everyone and getting away with it because churners are rare. That gap between "accurate" and "useful" is the whole story of this project.

## What I did

- Cleaned and prepared the data, handled the 10:1 class imbalance with **SMOTE** (applied only to training data, to avoid leaking synthetic signal into the test set).
- Trained three models — **Logistic Regression** (baseline), **Random Forest**, and **XGBoost** — and compared them honestly rather than just reporting the best-looking number.
- Found that the default 0.5 classification threshold was the actual problem, not the model. Tuning the Random Forest threshold down to 0.30 took recall from **12.8% → 78.4%**, at the cost of some precision — a trade-off that makes sense for churn, where missing a real churner is more expensive than one wasted retention offer.
- Ran **K-Means clustering** (K=4, chosen via elbow + silhouette analysis) to segment customers into personas: VIP Loyalists, Engaged Regulars, Mid-Tier At-Risk, and Disengaged At-Risk — each with distinct churn rates and revenue profiles.
- Used **SHAP** to explain the Random Forest's predictions. CSAT score came out as the dominant driver by a wide margin (more than 2x the next feature), which is a much more actionable finding for a business than a black-box accuracy number.
- Exported model outputs to a 5-page **Power BI dashboard** (executive overview, churn drivers, personas, financial impact, recommendations) with a custom theme built from scratch.

## Result

| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | 0.628 | 0.281 | 0.712 |
| Random Forest (threshold-tuned) | **0.784** | **0.381** | 0.790 |
| XGBoost (threshold-tuned) | 0.652 | 0.364 | 0.790 |

Random Forest, after threshold tuning, was the model I'd actually recommend deploying for a retention campaign — it catches the most at-risk customers, which is what matters when a missed churner costs more than a discount code.

## Stack

Python (pandas, scikit-learn, XGBoost, imbalanced-learn, SHAP) · Google Colab · Power BI

## Repo structure

```
├── notebook/             # full Colab notebook, pipeline end to end
├── data/                 # source + processed exports for Power BI
├── powerbi/              # .pbix file, custom theme JSON, screenshots
```

## Data source

E-Commerce Customer Insights and Churn Dataset, via Kaggle (nabihazahid)
