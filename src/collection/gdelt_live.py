"""
src/collection/gdelt_live.py

Fetches the latest GDELT GKG 15-minute file and Reuters RSS feed.
Designed to run on a scheduler (APScheduler or cron) for the live dashboard.

Outputs: appends to data/raw/gdelt_live.csv
"""

import io
import os
import zipfile
import feedparser
import pandas as pd
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

GDELT_MASTERLIST_URL = (
    "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
)
REUTERS_RSS_URLS = [
    "https://feeds.reuters.com/reuters/businessNews",
    "https://feeds.reuters.com/reuters/topNews",
]

OIL_KEYWORDS = [
    "oil",
    "opec",
    "crude",
    "petroleum",
    "energy",
    "wti",
    "brent",
    "iran",
    "saudi",
    "russia",
    "strait",
    "pipeline",
    "refinery",
    "sanctions",
    "barrel",
    "gas",
    "lng",
]

LIVE_OUTPUT = "data/raw/gdelt_live.csv"


# ── GDELT 15-min file ─────────────────────────────────────────────────────────


def fetch_latest_gdelt_gkg() -> pd.DataFrame | None:
    """Download the most recent GDELT GKG 15-min file and filter for oil themes."""
    try:
        resp = requests.get(GDELT_MASTERLIST_URL, timeout=10)
        resp.raise_for_status()

        # Last line of the masterlist = most recent file
        lines = [l.strip() for l in resp.text.strip().split("\n") if "gkg" in l]
        if not lines:
            print("No GKG files found in masterlist.")
            return None

        latest_url = lines[-1].split(" ")[-1]
        print(f"Fetching: {latest_url}")

        file_resp = requests.get(latest_url, timeout=30)
        file_resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(file_resp.content)) as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                # GKG v2 has 27 columns, no header
                df = pd.read_csv(
                    f, sep="\t", header=None, on_bad_lines="skip", low_memory=False
                )

        # Column indices: 0=DATE, 7=Themes, 15=V2Tone
        df = df[[0, 7, 15]].copy()
        df.columns = ["raw_date", "themes", "v2tone"]

        # Filter for oil-related themes
        oil_mask = (
            df["themes"]
            .fillna("")
            .str.upper()
            .str.contains(
                "OIL|OPEC|PETROLEUM|NATURAL_GAS|MARITIME|SANCTION", regex=True
            )
        )
        df = df[oil_mask].copy()

        if df.empty:
            return None

        # Parse tone (first value in comma-separated tuple)
        df["tone"] = pd.to_numeric(df["v2tone"].str.split(",").str[0], errors="coerce")
        df["timestamp"] = datetime.now(timezone.utc)
        df["source"] = "gdelt_live"

        return df[["timestamp", "tone", "source"]]

    except Exception as e:
        print(f"GDELT live fetch error: {e}")
        return None


# ── Reuters RSS ───────────────────────────────────────────────────────────────


def fetch_reuters_rss() -> pd.DataFrame:
    """Pull Reuters RSS feeds and filter for oil/energy headlines."""
    records = []
    for url in REUTERS_RSS_URLS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries:
                title = entry.get("title", "").lower()
                summary = entry.get("summary", "").lower()
                combined = title + " " + summary
                if any(kw in combined for kw in OIL_KEYWORDS):
                    records.append(
                        {
                            "timestamp": datetime.now(timezone.utc),
                            "headline": entry.get("title", ""),
                            "link": entry.get("link", ""),
                            "source": "reuters_rss",
                        }
                    )
        except Exception as e:
            print(f"Reuters RSS error ({url}): {e}")

    return pd.DataFrame(records)


# ── Append to live log ────────────────────────────────────────────────────────


def run_live_collection():
    os.makedirs("data/raw", exist_ok=True)

    results = []

    gdelt_df = fetch_latest_gdelt_gkg()
    if gdelt_df is not None and not gdelt_df.empty:
        avg_tone = gdelt_df["tone"].mean()
        results.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "gdelt_live",
                "avg_tone": avg_tone,
                "article_count": len(gdelt_df),
                "headline": None,
            }
        )
        print(f"GDELT live tone: {avg_tone:.4f} ({len(gdelt_df)} articles)")

    rss_df = fetch_reuters_rss()
    if not rss_df.empty:
        for _, row in rss_df.iterrows():
            results.append(
                {
                    "timestamp": row["timestamp"].isoformat(),
                    "source": "reuters_rss",
                    "avg_tone": None,  # scored by FinBERT in nlp/finbert_scorer.py
                    "article_count": 1,
                    "headline": row["headline"],
                }
            )
        print(f"Reuters RSS: {len(rss_df)} oil-related headlines")

    if results:
        new_df = pd.DataFrame(results)
        if os.path.exists(LIVE_OUTPUT):
            existing = pd.read_csv(LIVE_OUTPUT)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        combined.to_csv(LIVE_OUTPUT, index=False)
        print(f"Appended {len(results)} records → {LIVE_OUTPUT}")


if __name__ == "__main__":
    run_live_collection()
