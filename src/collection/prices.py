"""
src/collection/prices.py

Fetches:
  - WTI crude oil futures (CL=F) via yfinance
  - DXY dollar index (DX-Y.NYB)
  - Gold (GC=F) as control variable
  - EIA crude inventory (PET.WCRSTUS1.W) via EIA API (weekly, forward-filled to daily)
  - CPI (CPIAUCSL) via FRED

Outputs: data/processed/prices_macro.csv
"""

import os
import requests
import pandas as pd
import yfinance as yf
from fredapi import Fred
from dotenv import load_dotenv

load_dotenv()

START_DATE = "2022-01-01"
END_DATE = "2026-05-01"
FRED_KEY = os.getenv("FRED_API_KEY")
EIA_KEY = os.getenv("EIA_API_KEY")

TICKERS = {
    "wti": "CL=F",      # WTI crude oil front-month futures
    "dxy": "DX-Y.NYB",  # US dollar index
    "gold": "GC=F",     # Gold futures (control variable)
}

FRED_SERIES = {
    "cpi": "CPIAUCSL",  # CPI all urban consumers
}


def fetch_prices() -> pd.DataFrame:
    frames = []
    for name, ticker in TICKERS.items():
        print(f"Fetching {name} ({ticker})...")
        raw = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        if raw.empty or "Close" not in raw.columns:
            print(f"  WARNING: No data returned for {name} ({ticker}), skipping.")
            continue
        df = raw[["Close"]].copy()
        df.columns = [name]
        df.index.name = "date"
        frames.append(df)

    if not frames:
        raise RuntimeError(
            "yfinance returned no data for any ticker. "
            "Try: pip install --upgrade yfinance"
        )

    prices = pd.concat(frames, axis=1)
    prices.index = pd.to_datetime(prices.index)

    if "wti" not in prices.columns:
        raise RuntimeError("WTI (CL=F) data is required but could not be fetched.")

    # Compute WTI returns at multiple horizons
    prices["wti_pct_change"] = prices["wti"].pct_change(fill_method=None) * 100
    prices["wti_next_day_return"] = prices["wti_pct_change"].shift(-1)
    prices["wti_3day_return"] = prices["wti_pct_change"].shift(-3)

    return prices


def fetch_eia_inventory() -> pd.DataFrame:
    """Weekly US crude oil ending stocks via EIA API (PET.WCRSTUS1.W).
    Returns DataFrame with eia_inventory and eia_surprise columns.
    eia_surprise is computed on the pure weekly series before any date-mixing."""
    if not EIA_KEY:
        print("  WARNING: No EIA_API_KEY found. Skipping EIA inventory.")
        return pd.DataFrame()

    print("Fetching eia_inventory (PET.WCRSTUS1.W) from EIA API...")
    try:
        url = (
            f"https://api.eia.gov/v2/seriesid/PET.WCRSTUS1.W"
            f"?api_key={EIA_KEY}&start={START_DATE}&end={END_DATE}&out=json"
        )
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()["response"]["data"]
        s = pd.Series({d["period"]: float(d["value"]) for d in data})
        s.index = pd.to_datetime(s.index)
        s = s.sort_index()

        # API sometimes ignores start/end — filter explicitly
        s = s.loc[START_DATE:END_DATE]
        print(f"  EIA inventory rows: {len(s)}")

        # Compute surprise on the clean weekly series before any merging with
        # monthly CPI — mixing frequencies first corrupts the rolling window
        surprise = s - s.rolling(4).mean()

        return pd.DataFrame({"eia_inventory": s, "eia_surprise": surprise})
    except Exception as e:
        print(f"  WARNING: Could not fetch EIA inventory: {e}")
        return pd.DataFrame()


def fetch_macro() -> pd.DataFrame:
    frames = {}

    # EIA inventory (own API) — returns eia_inventory + eia_surprise pre-computed
    eia_df = fetch_eia_inventory()
    if not eia_df.empty:
        for col in eia_df.columns:
            frames[col] = eia_df[col]

    # FRED series
    if not FRED_KEY:
        print("WARNING: No FRED_API_KEY found. Skipping FRED data.")
    else:
        fred = Fred(api_key=FRED_KEY)
        for name, series_id in FRED_SERIES.items():
            print(f"Fetching {name} ({series_id}) from FRED...")
            try:
                s = fred.get_series(
                    series_id, observation_start=START_DATE, observation_end=END_DATE
                )
                frames[name] = s
            except Exception as e:
                print(f"  WARNING: Could not fetch {name} ({series_id}): {e}")

    if not frames:
        print("WARNING: No macro data retrieved. Continuing without macro controls.")
        return pd.DataFrame()

    macro = pd.DataFrame(frames)
    macro.index = pd.to_datetime(macro.index)
    macro.index.name = "date"

    return macro


def build_prices_macro():
    prices = fetch_prices()
    macro = fetch_macro()

    if not macro.empty:
        # Reindex macro to daily frequency (forward fill since it's weekly/monthly)
        macro_daily = macro.reindex(prices.index, method="ffill")
        combined = pd.concat([prices, macro_daily], axis=1)
    else:
        combined = prices

    combined = combined.dropna(subset=["wti"])  # drop days with no WTI price
    combined = combined.sort_index()

    os.makedirs("data/processed", exist_ok=True)
    out_path = "data/processed/prices_macro.csv"
    combined.to_csv(out_path)
    print(f"Saved → {out_path}  ({len(combined)} rows)")
    return combined


if __name__ == "__main__":
    df = build_prices_macro()
    print(df.tail())
