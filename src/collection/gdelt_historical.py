"""
src/collection/gdelt_historical.py

Pulls two things from GDELT via BigQuery (free tier, 1TB/month):
  1. GKG table  → daily avg sentiment tone for oil-related articles
  2. Events table → daily avg Goldstein geo-risk score for oil-producing countries

Outputs: data/processed/gdelt_daily.csv
"""

import os
import pandas as pd
from google.cloud import bigquery
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

START_DATE = "2022-01-01"
END_DATE = "2026-05-01"  # update to today when you run

PROJECT_ID = os.getenv("GCP_PROJECT_ID")

# Oil-related GDELT theme keywords (GKG Themes column is a semicolon-separated string)
OIL_THEMES = [
    "OIL",
    "OPEC",
    "PETROLEUM",
    "NATURAL_GAS",
    "WB_1274_OIL_PRODUCTION",
    "ENERGY_OIL",
    "MARITIME",  # captures strait closures, shipping disruptions
    "SANCTION",  # US/EU sanctions on oil producers
]

# Oil-producing / geopolitically relevant countries (FIPS codes used by GDELT)
OIL_COUNTRIES = ["SA", "IR", "RS", "AE", "IQ", "VE", "LY", "KW", "NG", "US"]

# ── Queries ───────────────────────────────────────────────────────────────────

GKG_QUERY = f"""
SELECT
  DATE(PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING))) AS date,
  AVG(CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64))         AS avg_tone,
  AVG(CAST(SPLIT(V2Tone, ',')[OFFSET(1)] AS FLOAT64))         AS avg_positive,
  AVG(CAST(SPLIT(V2Tone, ',')[OFFSET(2)] AS FLOAT64))         AS avg_negative,
  COUNT(*)                                                     AS article_count
FROM `gdelt-bq.gdeltv2.gkg`
WHERE DATE >= {START_DATE.replace('-', '')}000000
  AND DATE <= {END_DATE.replace('-', '')}235959
  AND (
    Themes LIKE '%OIL%'
    OR Themes LIKE '%OPEC%'
    OR Themes LIKE '%PETROLEUM%'
    OR Themes LIKE '%NATURAL_GAS%'
    OR Themes LIKE '%WB_1274_OIL%'
    OR Themes LIKE '%MARITIME%'
  )
GROUP BY date
ORDER BY date
"""

# GDELT Events table: Goldstein scale measures geopolitical stability
# Negative = destabilizing (conflict, sanctions), Positive = cooperative
EVENTS_QUERY = f"""
SELECT
  PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING))  AS date,
  AVG(GoldsteinScale)                             AS avg_goldstein,
  COUNT(*)                                        AS event_count,
  SUM(NumMentions)                                AS total_mentions
FROM `gdelt-bq.gdeltv2.events`
WHERE SQLDATE >= {START_DATE.replace('-', '')}
  AND SQLDATE <= {END_DATE.replace('-', '')}
  AND (
    -- Filter: at least one actor is an oil-producing country
    Actor1Geo_CountryCode IN ({', '.join([f"'{c}'" for c in OIL_COUNTRIES])})
    OR Actor2Geo_CountryCode IN ({', '.join([f"'{c}'" for c in OIL_COUNTRIES])})
  )
  AND (
    -- Filter: event involves conflict/sanction/military (most geopolitically relevant)
    EventRootCode IN ('14', '15', '16', '17', '18', '19', '20')  -- DEMAND, THREATEN, PROTEST, etc.
    OR EventRootCode IN ('08', '09', '10', '11', '12', '13')     -- YIELD, INVESTIGATE, DEMAND
  )
GROUP BY date
ORDER BY date
"""

# ── Main ──────────────────────────────────────────────────────────────────────


def fetch_gdelt_historical(force: bool = False) -> pd.DataFrame:
    out_path = "data/processed/gdelt_daily.csv"
    if not force and os.path.exists(out_path):
        print(f"  Loaded cached data from {out_path} (pass force=True to re-query BigQuery)")
        df = pd.read_csv(out_path, parse_dates=["date"])
        return df

    client = bigquery.Client(project=PROJECT_ID)

    print("Fetching GKG sentiment data from BigQuery...")
    gkg_df = client.query(GKG_QUERY).to_dataframe()
    gkg_df["date"] = pd.to_datetime(gkg_df["date"])
    print(f"  GKG rows: {len(gkg_df)}")

    print("Fetching Events geo-risk data from BigQuery...")
    events_df = client.query(EVENTS_QUERY).to_dataframe()
    events_df["date"] = pd.to_datetime(events_df["date"])
    print(f"  Events rows: {len(events_df)}")

    # Merge on date (outer join to keep days with only one source)
    merged = pd.merge(gkg_df, events_df, on="date", how="outer")
    merged = merged.sort_values("date").reset_index(drop=True)

    # Fill missing Goldstein scores with 0 (neutral) on days with no relevant events
    merged["avg_goldstein"] = merged["avg_goldstein"].fillna(0)
    merged["event_count"] = merged["event_count"].fillna(0)

    os.makedirs("data/processed", exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")

    return merged


if __name__ == "__main__":
    df = fetch_gdelt_historical()
    print(df.tail())
