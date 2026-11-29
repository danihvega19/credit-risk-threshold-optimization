# Credit Risk Scoring & Portfolio Threshold Optimization

End-to-end credit risk scoring pipeline built on the Kaggle *Give Me Some Credit* dataset, structured modularly to separate feature engineering and univariate analysis (`src/preprocessing.py`) from model training, probability calibration, and profit/risk optimization (`src/models.py` and `src/business_metrics.py`).

## Repository Structure

```text
├── data/
│   ├── raw/                  # cs-training.csv (excluded from Git)
│   └── processed/            # Train/val/test splits in Parquet format (excluded from Git)
├── figures/                  # 300 DPI charts exported for documentation
├── notebooks/
│   ├── 01_eda_and_woe_binning.ipynb
│   └── 02_modeling_and_business.ipynb
├── src/
│   ├── preprocessing.py        # Cleaning, stratified split, feature engineering, and IV
│   ├── models.py               # Logistic Regression, LightGBM, calibration, and evaluation
│   └── business_metrics.py     # Cutoff optimization (p*) and sensitivity analysis
├── .gitignore
└── README.md
```

## Methodology & Model Performance

* **Feature Engineering & Univariate Power:** Stratified train/validation/test split, outlier and missing-value treatment, and domain features (`weighted_delinquency_score`, `total_past_due_events`, `income_per_dependent`, `estimated_debt_service`, `high_utilization_flag`, and missingness indicators). Delinquency aggregates and revolving utilization stand out on `IV` and `SHAP` importance.
* **Discrimination & PD Calibration:** On the test set, `Logistic Regression` achieves `0.8355` ROC-AUC (`0.6710` Gini), `LightGBM (Raw)` achieves `0.8618` ROC-AUC (`0.7236` Gini), and `LightGBM (Calibrated PD)` via isotonic calibration preserves strong ranking (`0.8611` ROC-AUC, `0.7222` Gini) while closely matching empirical default rates across probability bins.

![Information Value](figures/01_iv_feature_importance.png)
![ROC and Calibration](figures/02_roc_gini_and_calibration.png)
![SHAP Summary](figures/03_shap_summary.png)

## Business Decision & Sensitivity Analysis

Portfolio approval policies ($\text{PD} < p^*$) are evaluated on the test set under the baseline assumptions of a **$10,000** loan size, **8%** net margin on performing loans, **65%** Loss Given Default (`LGD`), and a **4.5%** maximum approved-portfolio default rate:

* **Baseline Optimal Cutoff:** Under the baseline configuration (`LGD = 65%`, `Net Margin = 8%`), the constrained optimal threshold is **$`p^* = 0.097`$**, delivering a **+4,523,400 EUR** incremental gain over an unscreened approve-all policy while keeping realized default risk within the `4.5%` cap.
* **Sensitivity Across LGD & Net Margin:** Across `LGD` in `{50%, 65%, 80%}` and `Net Margin` in `{6%, 8%, 10%}`, empirical $p^*$ ranges from `0.088` to `0.168` and incremental gain vs. no scoring ranges from **+2,705,000 EUR** to **+6,726,000 EUR** on test.

| LGD | Net Margin | Empirical p* (Test) | Gain vs. No Scoring (EUR) |
| :--- | :---: | :---: | :---: |
| 50% | 6% | 0.097 | +3,519,800 |
| 50% | 8% | 0.139 | +3,043,400 |
| 50% | 10% | 0.168 | +2,705,000 |
| 65% | 6% | 0.088 | +5,056,500 |
| 65% | 8% | 0.097 | +4,523,400 |
| 65% | 10% | 0.139 | +4,033,500 |
| 80% | 6% | 0.088 | +6,726,000 |
| 80% | 8% | 0.097 | +6,050,400 |
| 80% | 10% | 0.097 | +5,527,000 |

![Threshold Optimization](figures/04_profit_threshold_optimization.png)
![LGD and Margin Sensitivity](figures/05_sensitivity_heatmap.png)

## Reproducibility

1. Download `cs-training.csv` from the **Give Me Some Credit** competition/dataset on Kaggle (`https://www.kaggle.com/c/GiveMeSomeCredit/data`) and place it at `data/raw/cs-training.csv`.
2. Run `notebooks/01_eda_and_woe_binning.ipynb` to compute feature `IV`, export `01_iv_feature_importance.png`, and save processed train/validation/test splits to `data/processed/`.
3. Run `notebooks/02_modeling_and_business.ipynb` to train and calibrate models, evaluate test performance, optimize $p^*$, run the sensitivity grid, and export figures `02` through `05` to `figures/`.
