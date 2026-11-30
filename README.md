# Credit Risk Scoring & Portfolio Threshold Optimization

End-to-end credit risk scoring pipeline built on the Kaggle *Give Me Some Credit* dataset. The repository is engineered with a modular architecture that separates data cleaning, feature engineering, and univariate predictive power analysis (`src/preprocessing.py`) from model training, isotonic probability calibration (`src/models.py`), and profit-driven cutoff optimization under risk constraints (`src/business_metrics.py`).

## Repository Structure

```text
├── data/
│   ├── raw/                  # cs-training.csv (excluded from Git)
│   └── processed/            # Train/val/test splits in Parquet format (excluded from Git)
├── figures/                  # 300 DPI charts exported for documentation
│   ├── 01_iv_feature_importance.png
│   ├── 02_roc_gini_and_calibration.png
│   ├── 03_shap_summary.png
│   ├── 04_profit_threshold_optimization.png
│   └── 05_sensitivity_heatmap.png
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

---

## 1. Data Preprocessing & Feature Engineering (`src/preprocessing.py`)

To prevent data leakage and preserve domain signal, raw credit records (`150,000` borrowers) undergo a structured preparation workflow before modeling:

* **Outlier & Sentinel Code Sanitization:**
  * In the delinquency history fields (`NumberOfTime30-59DaysPastDueNotWorse`, `NumberOfTime60-89DaysPastDueNotWorse`, and `NumberOfTimes90DaysLate`), special sentinel codes `96` and `98` are replaced with `NaN` so they are not misinterpreted as extreme delinquency counts.
  * Invalid ages (`age < 18`, such as `age = 0`) are recoded as `NaN`.
* **Missingness Indicators & Robust Imputation:**
  * Because missing financial disclosures often carry predictive risk signal, explicit binary flags (`missing_monthly_income` and `missing_dependents`) are created prior to imputing missing values with sample medians (`MonthlyIncome` and `NumberOfDependents`).
* **Domain Feature Engineering:**
  * `weighted_delinquency_score`: Severity-weighted composite of historical past-due events ($1\times\text{30–59d} + 2\times\text{60–89d} + 3\times\text{90+d}$).
  * `total_past_due_events`: Aggregate count of historical delinquency episodes across all buckets.
  * `income_per_dependent`: Household liquidity proxy computed as $\text{MonthlyIncome} / (\text{NumberOfDependents} + 1)$.
  * `estimated_debt_service`: Monetary monthly debt outflow proxy ($\text{DebtRatio} \times \text{MonthlyIncome}$).
  * `high_utilization_flag`: Binary indicator capturing severe revolving credit stress ($\text{RevolvingUtilizationOfUnsecuredLines} \ge 0.90$).
* **Stratified Splitting & Univariate Screening (`IV`):**
  * The dataset is partitioned using stratified sampling into **70% Train**, **15% Validation**, and **15% Test** sets (`train.parquet`, `val.parquet`, `test.parquet`), preserving the baseline default rate (~6.68%) across splits.
  * Univariate predictive power is evaluated exclusively on the training set via **Weight of Evidence (`WoE`)** and **Information Value (`IV`)** across quantile bins, confirming that `weighted_delinquency_score`, `RevolvingUtilizationOfUnsecuredLines`, and `total_past_due_events` exhibit strong predictive power ($\text{IV} > 0.30$).

![Information Value](figures/01_iv_feature_importance.png)

---

## 2. Modeling, Probability Calibration & Explainability (`src/models.py`)

Credit decisioning requires models that both **rank borrowers accurately** and **output well-calibrated Probabilities of Default (`PD`)**:

1. **Benchmark vs. Gradient Boosting:**
   * **Logistic Regression Baseline:** Built inside a `scikit-learn` `Pipeline` (`SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler` $\rightarrow$ `LogisticRegression`) to prevent leakage and establish a linear benchmark (`ROC-AUC = 0.8355`, `Gini = 0.6710`).
   * **LightGBM Classifier:** Trained on the engineered feature set (`n_estimators=400`, `learning_rate=0.03`, `num_leaves=31`), capturing non-linear interactions and increasing discrimination on the test set (`ROC-AUC = 0.8618`, `Gini = 0.7236`).
2. **Isotonic Probability Calibration:**
   * Tree-based ensembles can produce distorted raw probability estimates. Using `CalibratedClassifierCV(..., method="isotonic")` fitted strictly on the **validation set**, raw scores are mapped monotonically into calibrated `PD`s (`ROC-AUC = 0.8611`, `Gini = 0.7222`), closely aligning predicted `PD`s with observed default frequencies across deciles and tracking `Brier Score` and `PR-AUC` alongside `ROC-AUC`.
3. **Global & Local Explainability (`SHAP`):**
   * `TreeExplainer` `SHAP` values confirm that model decisions align with credit underwriting intuition: higher revolving line utilization, recurring past-due events, and younger borrower age monotonically drive higher predicted default risk.

![ROC and Calibration](figures/02_roc_gini_and_calibration.png)
![SHAP Summary](figures/03_shap_summary.png)

---

## 3. Business Application & Cutoff Optimization (`src/business_metrics.py`)

Rather than relying on an arbitrary classification threshold (such as $0.50$), the calibrated `PD` model is translated into an underwriting policy ($\text{Approve if } \text{PD} < p^*$) grounded in portfolio unit economics and risk appetite:

* **Unit Economics & Risk Appetite Assumptions:**
  * **Loan Principal:** `€10,000` per approved applicant
  * **Net Margin on Performing Loans ($R_{\text{good}}$):** `8%` (`+€800` net profit per non-defaulting loan)
  * **Loss Given Default ($\text{LGD}$):** `65%` (`-€6,500` net loss per defaulted loan)
  * **Portfolio Risk Cap:** Maximum realized default rate of `4.5%` among approved loans
* **Constrained Profit Optimization ($p^* = 0.097$):**
  * Evaluating 491 candidate cutoffs ($p \in [0.01, 0.50]$) on the test set identifies **$p^* = 0.097$** as the profit-maximizing cutoff that satisfies the `4.5%` default rate cap.
  * At $p^* = 0.097$, the strategy generates **~€11.55M** in net profit on the test portfolio versus **~€7.03M** under an unscreened *Approve-All* benchmark—an incremental value creation of **+€4,523,400** while maintaining approved portfolio default rates comfortably below `4.5%`.

![Threshold Optimization](figures/04_profit_threshold_optimization.png)

### Sensitivity Analysis (`LGD` vs. Net Margin)

To test policy robustness across shifting macroeconomic and pricing regimes, $p^*$ is re-optimized over a $3 \times 3$ grid of **LGD** (`50%`, `65%`, `80%`) and **Net Margin** (`6%`, `8%`, `10%`):

* Higher $\text{LGD}$ increases the cost of false approvals, tightening $p^*$ toward `0.088–0.097` and amplifying the incremental value of risk scoring up to **+€6,726,000** on test.
* Higher net margins on performing loans allow slightly looser cutoffs (up to $p^* = 0.168$ when $\text{LGD} = 50\%$ and $\text{Net Margin} = 10\%$) while still respecting the `4.5%` risk constraint.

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

![LGD and Margin Sensitivity](figures/05_sensitivity_heatmap.png)

---

## Reproducibility

1. Download `cs-training.csv` from the **Give Me Some Credit** competition/dataset on Kaggle (`https://www.kaggle.com/c/GiveMeSomeCredit/data`) and place it at `data/raw/cs-training.csv`.
2. Run `notebooks/01_eda_and_woe_binning.ipynb` to compute feature `IV`, export `figures/01_iv_feature_importance.png`, and save processed train/validation/test splits to `data/processed/`.
3. Run `notebooks/02_modeling_and_business.ipynb` to train and calibrate models, evaluate test performance, optimize $p^*$, run the sensitivity grid, and export figures `02` through `05` to `figures/`.

---

## Author & Contact

**Daniel Hernández Vega**  
* **GitHub:** [github.com/danihvega19](https://github.com/danihvega19)
* **LinkedIn:** [linkedin.com/in/daniel-hernandez-vega-624773386](https://www.linkedin.com/in/daniel-hernandez-vega-624773386)
