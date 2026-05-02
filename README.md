# WTI Crude Oil — Geopolitical Sentiment Signal
**FNCE 412 — Group 2 | Khanh Khuat, Jun Deng, Yuxin Xiao**

Predicts 3-day-ahead WTI crude oil returns using a composite geopolitical sentiment signal built from GDELT news data. The signal combines inverted GDELT tone (negative coverage = supply disruption fear = bullish for oil) with Goldstein geo-risk scores. OLS regression finds the composite is statistically significant (β = 1.44, p = 0.012, R² = 0.021) at a 3-day horizon, consistent with markets partially repricing on event day and fully adjusting over 2–3 days.

---

## Results

| Metric | Value |
|--------|-------|
| R² | 0.021 |
| Composite β | 1.44 (p = 0.012) |
| DXY β | −0.048 (p = 0.021) |
| F-statistic | p = 0.005 |
| Event study accuracy | 25/45 = 55.6% |
| Event study sample | Data-driven (z > 2σ news volume spikes) |

Key findings:
- Geopolitical sentiment predicts oil returns at a **3-day horizon**, not 1-day — consistent with partial price adjustment over 2–3 days as markets digest supply implications
- Tone sign is **inverted** relative to typical sentiment models — for oil, negative news proxies supply disruption fear and is bullish
- Event study uses **data-driven spike detection** (45 events auto-identified) rather than a hand-picked list, removing cherry-picking bias

---

## Data Sources

| Source | Data | Frequency |
|--------|------|-----------|
| GDELT via BigQuery | News tone + Goldstein geo-risk scores | Daily |
| Yahoo Finance (yfinance) | WTI futures (CL=F), DXY, Gold | Daily |
| EIA API | Crude oil ending stocks (PET.WCRSTUS1.W) | Weekly |
| FRED | CPI (CPIAUCSL) | Monthly |
| Guardian API | Event headlines for spike dates | Per-event |
| Reuters RSS | Live oil headlines | 15-min |

---

## Project Structure

```
FNCE412_Group2/
├── run_pipeline.py              # One-shot script: runs all 5 pipeline steps
├── dashboard/
│   └── app.py                   # Streamlit dashboard (3 tabs)
├── src/
│   ├── collection/
│   │   ├── gdelt_historical.py  # Pulls GDELT GKG + Events from BigQuery (cached)
│   │   ├── gdelt_live.py        # Live 15-min GDELT + Reuters RSS feed
│   │   └── prices.py            # WTI prices, EIA inventory, CPI
│   ├── nlp/
│   │   └── finbert_scorer.py    # FinBERT sentiment scoring for live headlines
│   ├── signals/
│   │   └── composite.py         # Builds composite signal from tone + Goldstein
│   └── analysis/
│       ├── regression.py        # OLS regression (3-day horizon, HC3 SEs)
│       └── event_study.py       # Data-driven event detection + Guardian headlines
└── data/
    ├── raw/                     # Live feed output (gdelt_live.csv)
    └── processed/               # Pipeline outputs (CSV)
```

---

## Setup

**Requirements: Python 3.11+**

```bash
pip install -r requirements.txt
```

Create `.env` in the project root:

```
GOOGLE_APPLICATION_CREDENTIALS=./wti-sentiment.json
GCP_PROJECT_ID=your-gcp-project-id
FRED_API_KEY=your-fred-api-key
EIA_API_KEY=your-eia-api-key
GUARDIAN_API_KEY=your-guardian-api-key
```

| Key | Where to get it | Cost |
|-----|-----------------|------|
| GCP credentials | Create a service account with BigQuery read access at [console.cloud.google.com](https://console.cloud.google.com) | Free tier (1TB/month) |
| FRED API key | [fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html) | Free |
| EIA API key | [eia.gov/opendata/register.php](https://www.eia.gov/opendata/register.php) | Free |
| Guardian API key | [open-platform.theguardian.com/access](https://open-platform.theguardian.com/access/) | Free |

**BigQuery quota note**: The full GDELT historical query (~1,500 days) consumes roughly 200–400 GB. Run it once — results are cached to `data/processed/gdelt_daily.csv` and reused on every subsequent run.

---

## Running the Pipeline

```bash
# Run all 5 steps
python3 run_pipeline.py

# Launch the dashboard
streamlit run dashboard/app.py
```

To rerun only signal + analysis without refetching data:

```bash
python3 -c "
from src.signals.composite import build_composite
from src.analysis.regression import run_regression
from src.analysis.event_study import run_event_study
build_composite()
run_regression()
run_event_study()
"
```

To force a fresh BigQuery pull (consumes quota):

```python
from src.collection.gdelt_historical import fetch_gdelt_historical
fetch_gdelt_historical(force=True)
```

---

## Signal Construction

```
composite = 0.4 × normalize(−avg_tone) + 0.6 × normalize(−avg_goldstein)
```

- **avg_tone**: GDELT V2Tone field averaged across oil-related articles per day. **Sign is inverted** — negative news coverage proxies supply disruption fear, which is bullish for oil prices.
- **avg_goldstein**: Goldstein scale from GDELT Events table (conflict/military events only). Also inverted — more destabilizing → higher composite.
- Both components are min-max normalized to [−1, +1] before blending.
- **No rolling mean** — smoothing was found to destroy event-day signal at every prediction horizon.
- Signal classification uses **top/bottom 20% percentile thresholds** (fires on ~20% of days in each direction).

---

## Event Study Methodology

Events are identified **data-driven** rather than hand-picked:

1. Compute z-score of daily oil news article count against a 30-day rolling baseline
2. Flag days where z > 2σ as geopolitical spike events (45 events detected, 2022–2026)
3. Fetch the top oil-related headline for each spike date from the Guardian API
4. Expected direction is determined by **actual WTI return** on the event day (not hardcoded)
5. Signal accuracy = fraction of spike days where signal direction matched actual return direction

This approach covers the full dataset automatically including events after any hardcoded list would end, and eliminates selection bias.

---

## Dashboard

Three tabs:

- **Live Signal** — current composite score, today's signal (bullish/bearish/neutral), latest Reuters headlines, 30-day composite sparkline
- **Historical** — dual-axis chart of WTI price vs composite score (2022–present) with detected event annotations and event study results table
- **Backtest & Regression** — cumulative returns for sentiment strategy vs buy-and-hold; OLS regression table with p-value color coding
