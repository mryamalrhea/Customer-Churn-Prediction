# Customer Churn Prediction

A machine learning project that predicts which telecom customers are likely to cancel their subscription, so the company can contact them with an offer before they leave.

## Problem

A telecom company loses about 26.5% of its customers. Winning back a lost customer costs far more than keeping one, so the goal is to rank customers by churn risk and focus retention campaigns on the riskiest ones.

## Dataset

Telco Customer Churn (Kaggle): 7,043 customers, 21 columns.
Target: `Churn` (Yes/No). The data is imbalanced: 26.5% churn, 73.5% stay.

## Approach

1. **EDA:** checked data types, missing values, and churn rate inside each category.
2. **Cleaning:** `TotalCharges` was stored as text. I converted it to numeric; 11 blank values (new customers with tenure = 0) were filled with 0. Dropped `customerID` (unique identifier, no predictive value).
3. **Split:** 80/20 train/test with `stratify` so the churn ratio stays the same in both sets.
4. **Pipeline:** `StandardScaler` for numeric columns, `OneHotEncoder` for categorical columns, then the model. Everything is fitted on the training set only, which avoids data leakage. After encoding there are 40 features.
5. **Evaluation:** precision, recall, F1, ROC-AUC and the confusion matrix, not accuracy alone (a model that always predicts "stay" would already reach about 73.5% accuracy).

## Results (test set, 1,409 customers, 374 real churners)

Metrics are for the churn class (1), at the default threshold of 0.5.

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.55 | 0.65 | 0.59 | 0.85 |
| Logistic Regression (`class_weight='balanced'`) | 0.81 | 0.52 | 0.63 | (fill in) |
| Random Forest (balanced) | 0.62 | 0.57 | 0.59 | 0.83 |
| XGBoost | 0.55 | 0.68 | 0.60 | 0.85 |

**Main finding:** the simple Logistic Regression ranks customers as well as the more complex models (ROC-AUC about 0.85 vs 0.83 for Random Forest and 0.85 for XGBoost). The relationships in this dataset are close to linear, so extra model complexity did not help. A simpler model is also easier to explain to the business.

Class weights moved Logistic Regression's recall from 0.55 to 0.81: 96 more churners were caught (302 vs 206 out of 374), at the cost of 164 more false alarms.

## Decision Threshold

The default threshold of 0.5 is not optimal for this problem. Lowering it catches more churners at the price of more false alarms. Using Logistic Regression (no class weights), the total cost depends on how much a missed churner costs compared with a wasted offer (cost = false alarms × 1 + missed churners × ratio):

| Threshold | Recall | Precision | False alarms | Missed churners | Cost (ratio 5:1) |
|---|---|---|---|---|---|
| 0.10 | 0.95 | 0.41 | 503 | 20 | 603 |
| 0.17 | 0.91 | 0.46 | 393 | 34 | **563** |
| 0.20 | 0.88 | 0.48 | 351 | 45 | 576 |
| 0.25 | 0.83 | 0.51 | 294 | 64 | 614 |
| 0.50 | 0.55 | 0.65 | 113 | 168 | 953 |

- If a missed churner costs 5× a wasted offer, the best threshold is about 0.17 (matches the theory: 1 / (1 + 5)).
- If it costs only 2×, the best range is wider, around 0.25 to 0.40.
- In every case the default 0.5 was worse, with about 40% higher cost than 0.20.
- Very low thresholds (0.10) mean contacting about 60% of all customers, which removes the value of the model.

**Recommendation:** use a threshold around 0.25 to 0.30 as a balance, and let the company set the final value from its real costs and campaign budget.

## Key Insights

From the EDA (churn rate inside each category):
- Month-to-month contracts: 42.7% churn, vs 11.3% (one year) and 2.8% (two years).
- Fiber optic customers: 41.9% churn, vs 19.0% for DSL and 7.4% with no internet.
- Electronic check payers: 45.3% churn, vs 15 to 19% for other payment methods.

From the Logistic Regression coefficients (associations, not proven causes):
- **Tenure** is the strongest protective factor: the longer the customer has been subscribed, the lower the churn risk. New customers are the riskiest.
- **Contract type:** month-to-month has roughly 3.9× the odds of churn compared with a two-year contract.
- **Fiber optic** has roughly 2.7× the odds of churn compared with DSL.
- Customers with **online security** churn less than those without.
- Electronic check and senior citizen status have only small effects once other factors are accounted for (they overlap with new customers and monthly contracts).
- `TotalCharges` has a positive coefficient, but it is strongly correlated with `tenure` (0.83), so it should not be read on its own.

## Recommendations

1. Offer incentives to move month-to-month customers to longer contracts, the largest controllable risk factor.
2. Run an onboarding or follow-up program in the first months of the subscription.
3. Review the quality and pricing of the Fiber optic service, and test whether promoting security services lowers churn.

## Limitations

- The threshold was chosen on the test set. In a real project it should be chosen on a separate validation set.
- Cost ratios (2:1 and 5:1) are assumptions. The company's real numbers would change the best threshold.
- Coefficients show association, not causation. Correlated features (`tenure` and `TotalCharges`) make individual coefficients harder to interpret.
- Only default hyperparameters were used for most models, with no tuning.

## How to Run

```
pip install pandas scikit-learn seaborn matplotlib xgboost
```

Download the dataset from Kaggle (Telco Customer Churn), place it next to the notebook, then open the notebook and run all cells from the top.

## Tech Stack

Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn
