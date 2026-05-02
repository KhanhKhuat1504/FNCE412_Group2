"""
src/signals/composite.py

Merges GDELT sentiment + Goldstein geo-risk scores into a single composite
signal and produces the final analysis-ready dataframe.

Composite Score = w_sentiment * normalized_tone + w_georisk * normalized_goldstein

Default weights: 0.4 sentiment, 0.6 geo-risk (geo-risk is thesis driver)

Outputs: data/processed/composite_signal.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

GDELT_PATH = "data/processed/gdelt_daily.csv"
PRICES_PATH = "data/processed/prices_macro.csv"
OUTPUT_PATH = "data/processed/composite_signal.csv"

# Weighting: geo-risk weighted higher per project thesis
W_SENTIMENT = 0.4
W_GEORISK = 0.6

# Percentile cutoffs for signal classification (top/bottom 20%)
SIGNAL_PERCENTILE = 0.20


def normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize a series to [-1, +1]."""
    s = series.dropna()
    if s.empty or s.std() == 0:
        return series * 0
    scaled = (series - series.min()) / (series.max() - series.min())
    return scaled * 2 - 1  # shift from [0,1] to [-1,1]


def build_composite() -> pd.DataFrame:
    # ── Load data ─────────────────────────────────────────────────────────────
    gdelt = pd.read_csv(GDELT_PATH, parse_dates=["date"])
    prices = pd.read_csv(PRICES_PATH, parse_dates=["date"], index_col="date")

    gdelt = gdelt.set_index("date")
    gdelt = gdelt.sort_index()
    prices = prices.sort_index()

    # Align to trading days (inner join keeps only days with both price + sentiment)
    merged = prices.join(gdelt, how="left")

    # ── Normalize scores to [-1, +1] ─────────────────────────────────────────
    # avg_tone: GDELT tone (already roughly -100 to +100, center near 0)
    # avg_goldstein: Goldstein scale (-10 to +10)
    #   NOTE: Goldstein -10 = destabilizing = BULLISH for oil price (supply fear)
    #         so we INVERT the Goldstein score before blending
    merged["norm_tone"] = normalize(-merged["avg_tone"])  # inverted: negative tone = supply fear = bullish for oil
    merged["norm_goldstein"] = normalize(-merged["avg_goldstein"])  # inverted

    # Forward fill missing sentiment days (weekends, holidays)
    merged["norm_tone"] = merged["norm_tone"].ffill()
    merged["norm_goldstein"] = merged["norm_goldstein"].ffill()

    # ── Composite score ───────────────────────────────────────────────────────
    merged["composite_raw"] = (
        W_SENTIMENT * merged["norm_tone"] + W_GEORISK * merged["norm_goldstein"]
    )

    # No smoothing — rolling mean was destroying event-day signal at every horizon
    merged["composite"] = merged["composite_raw"]

    # ── Directional signal (percentile-based thresholds) ─────────────────────
    # Use top/bottom 20% of the composite distribution so the signal fires on
    # ~20% of days rather than ~17% under the fixed ±0.15 cutoff.
    bull_cut = merged["composite"].quantile(1 - SIGNAL_PERCENTILE)
    bear_cut = merged["composite"].quantile(SIGNAL_PERCENTILE)
    print(f"  Thresholds — bullish: >{bull_cut:.4f}, bearish: <{bear_cut:.4f}")

    merged["signal"] = "neutral"
    merged.loc[merged["composite"] >= bull_cut, "signal"] = "bullish"
    merged.loc[merged["composite"] <= bear_cut, "signal"] = "bearish"

    # ── Lagged signal (use yesterday's signal for next-day prediction) ────────
    merged["signal_lag1"] = merged["signal"].shift(1)

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs("data/processed", exist_ok=True)
    merged.to_csv(OUTPUT_PATH)
    print(f"Saved → {OUTPUT_PATH}  ({len(merged)} rows)")

    # Quick summary
    print("\nSignal distribution:")
    print(merged["signal"].value_counts())
    print(f"\nComposite score stats:\n{merged['composite'].describe()}")

    return merged


if __name__ == "__main__":
    df = build_composite()
    print(df[["wti", "composite", "signal", "wti_next_day_return"]].tail(10))
