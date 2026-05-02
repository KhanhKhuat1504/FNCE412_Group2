"""
src/analysis/event_study.py

Data-driven event study: identifies geopolitical events as days where
oil-related news volume exceeded 2σ above the 30-day rolling mean,
then fetches the top GDELT headline for each spike date to label the event,
then measures whether the composite sentiment signal correctly classified
market direction on those days.
"""

import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SIGNAL_PATH = "data/processed/composite_signal.csv"
OUTPUT_PATH = "data/processed/event_study_results.csv"

WINDOW       = 3    # days before/after event for pre/post metrics
Z_THRESHOLD  = 2.0  # standard deviations above rolling mean to flag a spike
ROLLING_DAYS = 30   # rolling window for baseline news volume

GUARDIAN_API_URL = "https://content.guardianapis.com/search"
OIL_QUERY        = "oil OR opec OR crude OR petroleum OR sanctions"


def detect_spikes(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Return dates where article_count exceeded Z_THRESHOLD σ above the 30-day rolling mean."""
    vol = df["article_count"].fillna(0)
    rolling_mean = vol.rolling(ROLLING_DAYS, min_periods=10).mean()
    rolling_std  = vol.rolling(ROLLING_DAYS, min_periods=10).std()
    z_scores = (vol - rolling_mean) / rolling_std.replace(0, float("nan"))
    return z_scores[z_scores > Z_THRESHOLD].index


def fetch_top_headline(date: pd.Timestamp, api_key: str) -> str:
    """Query Guardian API for the top oil-related headline on a given date."""
    date_str = date.strftime("%Y-%m-%d")
    try:
        resp = requests.get(
            GUARDIAN_API_URL,
            params={
                "q":           OIL_QUERY,
                "from-date":   date_str,
                "to-date":     date_str,
                "api-key":     api_key,
                "show-fields": "headline",
                "page-size":   "3",
                "order-by":    "relevance",
            },
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json().get("response", {}).get("results", [])
        if results:
            fields = results[0].get("fields", {})
            return fields.get("headline", results[0].get("webTitle", "")).strip()
    except Exception:
        pass
    return ""


def run_event_study() -> pd.DataFrame:
    df = pd.read_csv(SIGNAL_PATH, parse_dates=["date"], index_col="date")
    df = df.sort_index()

    guardian_key = os.getenv("GUARDIAN_API_KEY", "")
    if not guardian_key:
        print("  WARNING: No GUARDIAN_API_KEY in .env — event labels will be blank.")
        print("  Get a free key at: https://open-platform.theguardian.com/access/")

    spike_dates = detect_spikes(df)
    print(f"  Detected {len(spike_dates)} news volume spikes (z > {Z_THRESHOLD}σ)")
    if guardian_key:
        print("  Fetching headlines from Guardian API...")

    results = []
    for i, event_date in enumerate(spike_dates):
        if event_date not in df.index:
            continue

        # Fetch top headline for this spike date
        headline = fetch_top_headline(event_date, guardian_key) if guardian_key else ""
        if guardian_key:
            time.sleep(0.5)  # stay within Guardian free tier rate limit

        # Pre-event average composite
        pre_start = event_date - pd.Timedelta(days=WINDOW)
        pre_score = df.loc[pre_start : event_date - pd.Timedelta(days=1), "composite"].mean()

        event_score   = df.loc[event_date, "composite"]
        signal_on_day = df.loc[event_date, "signal"]
        event_return  = df.loc[event_date, "wti_pct_change"] if "wti_pct_change" in df.columns else float("nan")

        post_end    = event_date + pd.Timedelta(days=WINDOW)
        post_return = df.loc[event_date:post_end, "wti_next_day_return"].mean()

        # Expected direction from actual return — removes hardcoded bias
        if pd.isna(event_return):
            expected_dir   = None
            signal_correct = None
        else:
            expected_dir      = "bullish" if event_return > 0 else "bearish"
            predicted_bullish = event_score > 0
            expected_bullish  = event_return > 0
            signal_correct    = predicted_bullish == expected_bullish

        results.append({
            "event_date":       event_date.strftime("%Y-%m-%d"),
            "event":            headline,
            "article_count":    int(df.loc[event_date, "article_count"]) if "article_count" in df.columns else None,
            "expected_dir":     expected_dir,
            "pre_avg_score":    round(pre_score, 4)   if not pd.isna(pre_score)    else None,
            "event_score":      round(event_score, 4) if not pd.isna(event_score)  else None,
            "signal_on_day":    signal_on_day,
            "signal_correct":   signal_correct,
            "event_day_return": round(event_return, 2) if not pd.isna(event_return) else None,
            "post_avg_return":  round(post_return, 2)  if not pd.isna(post_return)  else None,
        })

        print(f"  [{i+1}/{len(spike_dates)}] {event_date.date()} — {headline[:80]}")

    results_df = pd.DataFrame(results)
    os.makedirs("data/processed", exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    # Summary
    valid    = results_df["signal_correct"].notna()
    correct  = results_df.loc[valid, "signal_correct"].sum()
    total    = valid.sum()
    accuracy = correct / total * 100 if total > 0 else 0

    print(f"\nEvent Study Summary:")
    print(f"  Spike events detected: {len(results_df)}")
    print(f"  Signal accuracy:       {correct}/{total} = {accuracy:.1f}%")
    print(f"\n{results_df[['event_date','event','signal_on_day','signal_correct','event_day_return']].to_string()}")
    print(f"\nSaved → {OUTPUT_PATH}")

    return results_df


if __name__ == "__main__":
    run_event_study()
