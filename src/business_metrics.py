import numpy as np
import pandas as pd


def evaluate_thresholds(
    y_true,
    probs,
    loan_amount: float = 10_000.0,
    net_margin: float = 0.08,
    lgd: float = 0.65,
    max_approved_default_rate: float = 0.045,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict, float]:
  y_arr = np.asarray(y_true).astype(int)
  p_arr = np.asarray(probs).astype(float)

  if thresholds is None:
    thresholds = np.linspace(0.01, 0.50, 491)

  profit_good = loan_amount * net_margin
  loss_bad = -loan_amount * lgd

  # Baseline: approve all applicants without scoring
  all_defaults = int(y_arr.sum())
  all_non_defaults = int(len(y_arr) - all_defaults)
  baseline_profit = float(
      all_non_defaults * profit_good + all_defaults * loss_bad
  )

  records = []
  for th in thresholds:
    approved_mask = p_arr < th
    n_approved = int(approved_mask.sum())
    if n_approved == 0:
      records.append({
          "threshold": float(th),
          "approved_count": 0,
          "approval_rate": 0.0,
          "approved_default_rate": 0.0,
          "profit_eur": 0.0,
          "meets_risk_cap": True,
      })
      continue

    y_app = y_arr[approved_mask]
    n_bad = int(y_app.sum())
    n_good = n_approved - n_bad
    default_rate = n_bad / n_approved
    profit = float(n_good * profit_good + n_bad * loss_bad)

    records.append({
        "threshold": float(th),
        "approved_count": n_approved,
        "approval_rate": n_approved / len(y_arr),
        "approved_default_rate": default_rate,
        "profit_eur": profit,
        "meets_risk_cap": bool(default_rate <= max_approved_default_rate),
    })

  df_th = pd.DataFrame(records)
  feasible = df_th[df_th["meets_risk_cap"]]
  if not feasible.empty:
    best_idx = feasible["profit_eur"].idxmax()
  else:
    best_idx = df_th["profit_eur"].idxmax()

  best_row = df_th.loc[best_idx].to_dict()
  return df_th, best_row, baseline_profit


def run_sensitivity_analysis(
    y_true,
    probs,
    loan_amount: float = 10_000.0,
    max_approved_default_rate: float = 0.045,
    lgd_grid: list[float] | None = None,
    margin_grid: list[float] | None = None,
) -> pd.DataFrame:
  if lgd_grid is None:
    lgd_grid = [0.50, 0.65, 0.80]
  if margin_grid is None:
    margin_grid = [0.06, 0.08, 0.10]

  rows = []
  for lgd in lgd_grid:
    for net_margin in margin_grid:
      _, best_row, baseline_profit = evaluate_thresholds(
          y_true=y_true,
          probs=probs,
          loan_amount=loan_amount,
          net_margin=net_margin,
          lgd=lgd,
          max_approved_default_rate=max_approved_default_rate,
      )
      gain_eur = float(best_row["profit_eur"]) - baseline_profit
      rows.append({
          "LGD": f"{lgd:.0%}",
          "Net Margin": f"{net_margin:.0%}",
          "Empirical p* (Test)": round(float(best_row["threshold"]), 3),
          "Gain vs. No Scoring (EUR)": f"{gain_eur:+,.0f}",
      })

  return pd.DataFrame(rows)