from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_feature_columns(
    df: pd.DataFrame, target_col: str = "SeriousDlqin2yrs"
) -> list[str]:
  return [c for c in df.columns if c != target_col]


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = 42,
) -> dict:
  logreg_pipe = Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler()),
      ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
  ])
  logreg_pipe.fit(X_train, y_train)

  lgbm_raw = LGBMClassifier(
      n_estimators=400,
      learning_rate=0.03,
      num_leaves=31,
      subsample_for_bin=50_000,
      random_state=random_state,
      n_jobs=-1,
      verbose=-1,
  )
  lgbm_raw.fit(X_train, y_train)

  # Calibrate fitted LightGBM on validation set
  try:
    lgbm_cal = CalibratedClassifierCV(
        estimator=FrozenEstimator(lgbm_raw), method="isotonic"
    )
    lgbm_cal.fit(X_val, y_val)
  except Exception:
    lgbm_cal = CalibratedClassifierCV(
        estimator=lgbm_raw, method="isotonic", cv="prefit"
    )
    lgbm_cal.fit(X_val, y_val)

  return {
      "Logistic Regression": logreg_pipe,
      "LightGBM (Raw)": lgbm_raw,
      "LightGBM (Calibrated PD)": lgbm_cal,
  }


def evaluate_models(models: dict, X_test: pd.DataFrame, y_test) -> pd.DataFrame:
  y_true = np.asarray(y_test)
  rows = []
  for name, model in models.items():
    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_true, probs)
    gini = 2.0 * auc - 1.0
    pr_auc = average_precision_score(y_true, probs)
    brier = brier_score_loss(y_true, probs)
    rows.append({
        "model": name,
        "roc_auc": round(float(auc), 4),
        "gini": round(float(gini), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4),
    })
  return pd.DataFrame(rows)