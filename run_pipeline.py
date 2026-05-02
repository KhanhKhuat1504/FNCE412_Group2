"""
run_pipeline.py

One-shot script to run the full historical pipeline end to end.
Run this once to build all processed data, then launch the dashboard.

Usage:
    python run_pipeline.py
    streamlit run dashboard/app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.collection.gdelt_historical import fetch_gdelt_historical
from src.collection.prices import build_prices_macro
from src.signals.composite import build_composite
from src.analysis.regression import run_regression
from src.analysis.event_study import run_event_study


def main():
    print("=" * 60)
    print("WTI Sentiment Signal — Full Pipeline")
    print("=" * 60)

    print("\n[1/5] Fetching GDELT historical data from BigQuery...")
    fetch_gdelt_historical()

    print("\n[2/5] Fetching WTI prices and macro data...")
    build_prices_macro()

    print("\n[3/5] Building composite signal...")
    build_composite()

    print("\n[4/5] Running OLS regression...")
    run_regression()

    print("\n[5/5] Running event study...")
    run_event_study()

    print("\n" + "=" * 60)
    print("Pipeline complete! Launch dashboard with:")
    print("  streamlit run dashboard/app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
