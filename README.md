# Rossmann Store Sales: 6-Week Daily Sales Forecasting

Team project for *Applications of AI in Supply Chain Management* (CC01, Group 6), Ho Chi Minh City University of Technology (HCMUT, VNU-HCM). Based on the [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) Kaggle competition.

## Problem
Rossmann is a German drugstore chain. A store manager must decide staff hours for each trading day. We forecast **daily sales per store, 42 days ahead**, so rosters and replenishment can be planned from a central model instead of manual manager estimates.

## Results (final 6-week holdout, 40,282 store-days)
| Model | MAE (EUR) | vs. baseline | RMSPE |
|---|---|---|---|
| Baseline (same weekday, 6 weeks earlier) | 995 | - | 0.203 |
| Ridge | 1,067 | +7.2% | 0.233 |
| Decision Tree | 820 | -17.6% | 0.166 |
| **Random Forest** | **721** | **-27.5%** | **0.147** |
| MLP | 761 | -23.5% | 0.153 |

![Actual vs forecast](images/test_actual_vs_pred.png)

Promotions and each store's recent sales level drive the forecast most:

![Feature importance](images/feature_importance.png)

## Approach
- **Data:** join `train.csv` (1,017,209 store-days) with `store.csv` (1,115 stores), validate keys and missing values.
- **No leakage:** sales-history features (`lag_42`, `roll_mean_28`, `roll_mean_91`) only use sales known 42 days before the target date. Same-day `Customers` is excluded.
- **Validation:** 3 expanding-window time folds plus a final 42-day holdout (no random split).
- **Models:** Ridge, Decision Tree, Random Forest, MLP, tuned by grid search on validation MAE.

![CV folds](images/cv_folds.png)

## Repository
- `rossmann_pipeline.py`: data preparation, features and validation
- `models.py`: model definitions and tuning

## Getting the data
The competition data is **not redistributed here** (licence: "Subject to Competition Rules"). Download `train.csv`, `store.csv`, `test.csv` from the [competition data page](https://www.kaggle.com/competitions/rossmann-store-sales/data) and place them in `data/raw/`.

## Limitations
Six summer weeks with no public holidays; models trained on a 100k-row sample; point forecasts only; no causal estimate of promotion effect.

## Team
- **Phạm Nam Anh:** team lead, data preparation and validation design
- **Vương Ngọc Nguyên Vũ:** machine learning models
- **Nguyễn Hoàng Thiên Phong:** team member

Original repository: https://github.com/hguyenvxf/AIA-Project
