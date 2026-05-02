"""
src/analysis/regression.py

OLS regression: composite sentiment score → next-day WTI % change

Model:
  wti_3day_return = β0 + β1*composite + β2*dxy + β3*wti_lag1 + ε

Outputs regression summary to console and saves table to data/processed/regression_results.csv
"""

import pandas as pd
import statsmodels.api as sm
import os

SIGNAL_PATH = "data/processed/composite_signal.csv"


def run_regression() -> None:
    df = pd.read_csv(SIGNAL_PATH, parse_dates=["date"], index_col="date")
    df = df.dropna(subset=["wti_3day_return", "composite"])

    # ── Features ──────────────────────────────────────────────────────────────
    features = ["composite"]
    optional = ["dxy", "wti_pct_change"]  # controls

    for col in optional:
        if col in df.columns and df[col].notna().sum() > 100:
            features.append(col)

    # Rename wti_pct_change → wti_lag1 for clarity
    if "wti_pct_change" in features:
        df["wti_lag1"] = df["wti_pct_change"]
        features = [f if f != "wti_pct_change" else "wti_lag1" for f in features]

    X = df[features].copy()
    y = df["wti_3day_return"].copy()

    # Drop rows with any NaN in X
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    X = sm.add_constant(X)

    # ── OLS ───────────────────────────────────────────────────────────────────
    model = sm.OLS(y, X).fit(cov_type="HC3")  # HC3 = heteroskedasticity-robust SEs
    print(model.summary())

    # ── Save results table ────────────────────────────────────────────────────
    results = pd.DataFrame(
        {
            "coef": model.params,
            "std_err": model.bse,
            "t_stat": model.tvalues,
            "p_value": model.pvalues,
            "ci_lower": model.conf_int()[0],
            "ci_upper": model.conf_int()[1],
        }
    )

    os.makedirs("data/processed", exist_ok=True)
    results.to_csv("data/processed/regression_results.csv")
    print(f"\nR² = {model.rsquared:.4f}  |  Adj-R² = {model.rsquared_adj:.4f}")
    print(f"N = {int(model.nobs)}")

    # ── Interpretation helper ─────────────────────────────────────────────────
    composite_coef = model.params.get("composite", None)
    composite_pval = model.pvalues.get("composite", None)
    if composite_coef is not None:
        direction = "positive" if composite_coef > 0 else "negative"
        sig = (
            "statistically significant"
            if composite_pval < 0.05
            else "NOT statistically significant"
        )
        print(
            f"\nKey finding: Composite score has a {direction} relationship with next-day WTI return."
        )
        print(f"  β = {composite_coef:.4f}, p = {composite_pval:.4f} ({sig})")


if __name__ == "__main__":
    run_regression()
