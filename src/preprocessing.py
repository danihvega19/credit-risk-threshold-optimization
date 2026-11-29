from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def get_project_root() -> Path:
  return Path(__file__).resolve().parents[1]


def load_raw_data(raw_path: Path | None = None) -> pd.DataFrame:
  path = (
      raw_path
      if raw_path is not None
      else get_project_root() / "data" / "raw" / "cs-training.csv"
  )
  df = pd.read_csv(path)
  if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
  return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
  out = df.copy()

  # Clean extreme/invalid values in delinquency and age columns
  for col in [
      "NumberOfTime30-59DaysPastDueNotWorse",
      "NumberOfTime60-89DaysPastDueNotWorse",
      "NumberOfTimes90DaysLate",
  ]:
    if col in out.columns:
      out[col] = out[col].replace([96, 98], np.nan)

  if "age" in out.columns:
    out.loc[out["age"] < 18, "age"] = np.nan

  # Missing indicators and imputations
  if "MonthlyIncome" in out.columns:
    out["missing_monthly_income"] = out["MonthlyIncome"].isna().astype(int)
    income_median = out["MonthlyIncome"].median()
    out["MonthlyIncome"] = out["MonthlyIncome"].fillna(income_median)
  else:
    out["missing_monthly_income"] = 0

  if "NumberOfDependents" in out.columns:
    out["missing_dependents"] = out["NumberOfDependents"].isna().astype(int)
    dependents_median = out["NumberOfDependents"].median()
    out["NumberOfDependents"] = out["NumberOfDependents"].fillna(
        dependents_median
    )
  else:
    out["missing_dependents"] = 0

  # Domain ratios and delinquency aggregates
  if (
      "MonthlyIncome" in out.columns
      and "NumberOfDependents" in out.columns
      and "income_per_dependent" not in out.columns
  ):
    out["income_per_dependent"] = out["MonthlyIncome"] / (
        out["NumberOfDependents"] + 1.0
    )

  if (
      "DebtRatio" in out.columns
      and "MonthlyIncome" in out.columns
      and "estimated_debt_service" not in out.columns
  ):
    out["estimated_debt_service"] = out["DebtRatio"] * out["MonthlyIncome"]

  if (
      "RevolvingUtilizationOfUnsecuredLines" in out.columns
      and "high_utilization_flag" not in out.columns
  ):
    out["high_utilization_flag"] = (
        out["RevolvingUtilizationOfUnsecuredLines"] >= 0.90
    ).astype(int)

  late_cols = [
      c
      for c in [
          "NumberOfTime30-59DaysPastDueNotWorse",
          "NumberOfTime60-89DaysPastDueNotWorse",
          "NumberOfTimes90DaysLate",
      ]
      if c in out.columns
  ]
  if late_cols:
    out["total_past_due_events"] = out[late_cols].sum(axis=1, min_count=1)
    out["weighted_delinquency_score"] = (
        1.0 * out.get("NumberOfTime30-59DaysPastDueNotWorse", 0.0).fillna(0.0)
        + 2.0 * out.get("NumberOfTime60-89DaysPastDueNotWorse", 0.0).fillna(0.0)
        + 3.0 * out.get("NumberOfTimes90DaysLate", 0.0).fillna(0.0)
    )

  return out


def compute_iv_table(
    df: pd.DataFrame, target_col: str = "SeriousDlqin2yrs", bins: int = 10
) -> pd.DataFrame:
  rows = []
  y = df[target_col].astype(int)
  total_good = max((y == 0).sum(), 1)
  total_bad = max((y == 1).sum(), 1)

  for col in df.columns:
    if col == target_col:
      continue
    s = df[col]
    try:
      binned = pd.qcut(s, q=bins, duplicates="drop").astype(str)
    except Exception:
      binned = s.fillna("Missing").astype(str)

    grouped = pd.DataFrame({"bin": binned, "y": y}).groupby(
        "bin", observed=False
    )["y"]
    bad = grouped.sum()
    count = grouped.count()
    good = count - bad

    # Smooth zeros to avoid division by zero / log(0)
    dist_good = (good + 0.5) / (total_good + 0.5 * len(grouped))
    dist_bad = (bad + 0.5) / (total_bad + 0.5 * len(grouped))
    woe = np.log(dist_good / dist_bad)
    iv = float(np.sum((dist_good - dist_bad) * woe))

    rows.append({"feature": col, "IV": iv})

  return (
      pd.DataFrame(rows)
      .sort_values("IV", ascending=False)
      .reset_index(drop=True)
  )


def split_and_save_datasets(
    df: pd.DataFrame,
    target_col: str = "SeriousDlqin2yrs",
    output_dir: Path | None = None,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
  out_dir = (
      output_dir
      if output_dir is not None
      else get_project_root() / "data" / "processed"
  )
  out_dir.mkdir(parents=True, exist_ok=True)

  train_df, temp_df = train_test_split(
      df, test_size=0.30, stratify=df[target_col], random_state=random_state
  )
  val_df, test_df = train_test_split(
      temp_df,
      test_size=0.50,
      stratify=temp_df[target_col],
      random_state=random_state,
  )

  splits = {"train": train_df, "val": val_df, "test": test_df}
  for name, part in splits.items():
    part.to_parquet(out_dir / f"{name}.parquet", index=False)

  return splits