# Comparing Classifiers — Bank Telemarketing

**Required Assignment 17.1** — Comparing K-Nearest Neighbors, Logistic Regression, Decision Trees, and Support Vector Machines on the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/ml/datasets/bank+marketing).

## Notebook

**[comparing_classifiers.ipynb](comparing_classifiers.ipynb)** — Full analysis notebook with EDA, modeling, and recommendations.

## Business Problem

A Portuguese banking institution runs telephone marketing campaigns to sell term deposits. Only ~11% of contacted clients subscribe, making agent time a costly resource. The goal is to build a classifier that identifies high-probability subscribers **before** a call is placed, so marketing efforts can be prioritized effectively.

## Key Findings

| Finding | Detail |
|---------|--------|
| Class imbalance | 88.7% of clients did not subscribe; accuracy alone is misleading |
| Best model (tuned) | **Decision Tree** achieved the highest F1 score (Test F1 ≈ 0.31, CV F1 ≈ 0.32) |
| Best model (defaults) | **K-Nearest Neighbors** led among untuned models (Test F1 ≈ 0.31) |
| Most interpretable | **Logistic Regression** — previous campaign success, contact channel, and month are top predictors |
| Overfitting risk | Decision Trees overfit with default settings; tuning with `min_samples_leaf=10` improved generalization |
| Speed vs. performance | SVM matches other models on F1 but takes ~40× longer to train |

## Actionable Recommendations

1. **Prioritize clients with prior successful campaign outcomes** — strongest positive predictor of subscription.
2. **Prefer cellular over landline contact** — higher conversion rates observed.
3. **Schedule campaigns in high-conversion months** (March, September–December) and avoid low-conversion periods (May–August).
4. **Use F1 score (not accuracy)** to evaluate models due to severe class imbalance.
5. **Pilot an A/B test** — contact model-scored clients vs. a random control group to measure real-world conversion lift.

## Project Structure

```
ComparingClassifiers/
├── comparing_classifiers.ipynb   # Main analysis notebook
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── CRISP-DM-BANK.pdf             # Reference paper (Moro et al., 2014)
├── data/
│   ├── bank-additional-full.csv  # Full dataset (41,188 records)
│   └── bank-additional.csv       # 10% sample (4,119 records)
└── images/                       # Saved visualizations
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook comparing_classifiers.ipynb
```

## Data Source

Moro, S., Cortez, P., & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*, 62, 22–31. [UCI Repository](https://archive.ics.uci.edu/ml/datasets/bank+marketing)
