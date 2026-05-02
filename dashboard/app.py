"""
dashboard/app.py

Streamlit dashboard — three tabs:
  1. Live Signal    — today's composite score, current signal, latest headlines
  2. Historical     — WTI price vs composite score chart (2022–today)
  3. Backtest       — signal strategy vs buy-and-hold + regression table
"""

import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from datetime import datetime, timedelta

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="WTI Geopolitical Sentiment Signal",
    page_icon="🛢️",
    layout="wide",
)

st.title("🛢️ WTI Crude Oil — Geopolitical Sentiment Signal")
st.caption("FNCE 412 — Group 2 | Khanh Khuat, Jun Deng, Yuxin Xiao")

# ── Data loaders ──────────────────────────────────────────────────────────────


@st.cache_data(ttl=900)  # refresh every 15 minutes
def load_signal():
    path = "data/processed/composite_signal.csv"
    if not os.path.exists(path):
        st.error("Run the pipeline first: python src/signals/composite.py")
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df.sort_index()


@st.cache_data(ttl=900)
def load_events():
    path = "data/processed/event_study_results.csv"
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["event_date"])


@st.cache_data(ttl=900)
def load_regression():
    path = "data/processed/regression_results.csv"
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0)


@st.cache_data(ttl=900)
def load_live():
    path = "data/raw/gdelt_live.csv"
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])


df = load_signal()
events = load_events()
reg_df = load_regression()
live_df = load_live()

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(
    ["📡 Live Signal", "📈 Historical", "📊 Backtest & Regression"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Live Signal
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    if df.empty:
        st.warning("No data loaded.")
    else:
        latest = df.iloc[-1]
        today = df.index[-1].strftime("%B %d, %Y")

        col1, col2, col3, col4 = st.columns(4)

        signal = latest.get("signal", "neutral")
        signal_color = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}.get(
            signal, "⚪"
        )

        col1.metric("Today's Signal", f"{signal_color} {signal.upper()}")
        col2.metric("Composite Score", f"{latest.get('composite', 0):.3f}")
        col3.metric("WTI Price", f"${latest.get('wti', 0):.2f}")
        col4.metric("Data as of", today)

        st.divider()

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("📰 Latest Oil Headlines (Reuters RSS)")
            if not live_df.empty:
                headlines = (
                    live_df[live_df["source"] == "reuters_rss"]
                    .sort_values("timestamp", ascending=False)
                    .head(10)
                )
                if not headlines.empty:
                    for _, row in headlines.iterrows():
                        ts = pd.to_datetime(row["timestamp"]).strftime("%H:%M UTC")
                        st.write(f"**{ts}** — {row['headline']}")
                else:
                    st.info(
                        "No live headlines yet. Run: python src/collection/gdelt_live.py"
                    )
            else:
                st.info("No live data yet.")

        with col_b:
            st.subheader("🌍 Recent Geo-Risk Score (7-day)")
            recent = df.tail(30)[["composite", "avg_goldstein"]].dropna()
            if not recent.empty:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=recent.index,
                        y=recent["composite"],
                        name="Composite Score",
                        line=dict(color="#f0a500", width=2),
                    )
                )
                fig.add_hline(
                    y=0.15,
                    line_dash="dot",
                    line_color="green",
                    annotation_text="Bullish threshold",
                )
                fig.add_hline(
                    y=-0.15,
                    line_dash="dot",
                    line_color="red",
                    annotation_text="Bearish threshold",
                )
                fig.update_layout(
                    height=350,
                    margin=dict(l=20, r=20, t=30, b=20),
                    plot_bgcolor="#0f1117",
                    paper_bgcolor="#0f1117",
                    font_color="white",
                )
                st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Historical Chart
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    if df.empty:
        st.warning("No data loaded.")
    else:
        # Date range selector
        col1, col2 = st.columns(2)
        min_date = df.index.min().date()
        max_date = df.index.max().date()
        start = col1.date_input(
            "From", value=min_date, min_value=min_date, max_value=max_date
        )
        end = col2.date_input(
            "To", value=max_date, min_value=min_date, max_value=max_date
        )

        view = df.loc[str(start) : str(end)]

        # Dual-axis chart: WTI price + composite score
        fig = go.Figure()

        # WTI price
        fig.add_trace(
            go.Scatter(
                x=view.index,
                y=view["wti"],
                name="WTI Price (USD)",
                line=dict(color="#4e9af1", width=2),
                yaxis="y1",
            )
        )

        # Composite score
        fig.add_trace(
            go.Scatter(
                x=view.index,
                y=view["composite"],
                name="Composite Sentiment Score",
                line=dict(color="#f0a500", width=1.5),
                yaxis="y2",
            )
        )

        # Overlay geopolitical event annotations
        if not events.empty:
            for _, ev in events.iterrows():
                ev_date = pd.Timestamp(ev["event_date"])
                if pd.Timestamp(start) <= ev["event_date"] <= pd.Timestamp(end):
                    fig.add_vline(
                        x=ev_date.timestamp() * 1000,
                        line_dash="dot",
                        line_color="rgba(255,100,100,0.5)",
                        annotation_text=ev["event"][:30],
                        annotation_font_size=9,
                    )

        fig.update_layout(
            title="WTI Price vs. Geopolitical Sentiment Score",
            height=500,
            yaxis=dict(title="WTI Price (USD)", side="left"),
            yaxis2=dict(
                title="Composite Score", side="right", overlaying="y", range=[-1.5, 1.5]
            ),
            legend=dict(x=0, y=1),
            hovermode="x unified",
            plot_bgcolor="#0f1117",
            paper_bgcolor="#0f1117",
            font_color="white",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Event study table
        if not events.empty:
            st.subheader("📌 Geopolitical Event Study")
            display_cols = [
                "event_date",
                "event",
                "expected_dir",
                "signal_on_day",
                "signal_correct",
                "event_day_return",
                "post_avg_return",
            ]
            show = events[[c for c in display_cols if c in events.columns]].copy()
            show["signal_correct"] = show["signal_correct"].map(
                {True: "✅", False: "❌"}
            )
            st.dataframe(show, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Backtest & Regression
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    if df.empty:
        st.warning("No data loaded.")
    else:
        col_left, col_right = st.columns(2)

        # ── Backtest ──────────────────────────────────────────────────────────
        with col_left:
            st.subheader("📈 Strategy vs. Buy-and-Hold")

            bt = df[["wti", "signal_lag1", "wti_pct_change"]].dropna().copy()

            # Strategy: long when yesterday's signal was bullish, flat otherwise
            bt["strategy_return"] = bt.apply(
                lambda r: r["wti_pct_change"] if r["signal_lag1"] == "bullish" else 0,
                axis=1,
            )

            bt["strategy_cumulative"] = (1 + bt["strategy_return"] / 100).cumprod()
            bt["bah_cumulative"] = (1 + bt["wti_pct_change"] / 100).cumprod()

            fig2 = go.Figure()
            fig2.add_trace(
                go.Scatter(
                    x=bt.index,
                    y=bt["strategy_cumulative"],
                    name="Sentiment Strategy",
                    line=dict(color="#f0a500"),
                )
            )
            fig2.add_trace(
                go.Scatter(
                    x=bt.index,
                    y=bt["bah_cumulative"],
                    name="Buy & Hold WTI",
                    line=dict(color="#4e9af1"),
                )
            )
            fig2.update_layout(
                height=350,
                yaxis_title="Cumulative Return",
                plot_bgcolor="#0f1117",
                paper_bgcolor="#0f1117",
                font_color="white",
            )
            st.plotly_chart(fig2, use_container_width=True)

            # Quick stats
            strat_total = (bt["strategy_cumulative"].iloc[-1] - 1) * 100
            bah_total = (bt["bah_cumulative"].iloc[-1] - 1) * 100
            c1, c2 = st.columns(2)
            c1.metric("Strategy Total Return", f"{strat_total:.1f}%")
            c2.metric("Buy & Hold Total Return", f"{bah_total:.1f}%")

        # ── Regression ────────────────────────────────────────────────────────
        with col_right:
            st.subheader("📐 OLS Regression Results")
            if not reg_df.empty:
                st.dataframe(
                    reg_df.style.format(
                        {
                            "coef": "{:.4f}",
                            "std_err": "{:.4f}",
                            "t_stat": "{:.3f}",
                            "p_value": "{:.4f}",
                            "ci_lower": "{:.4f}",
                            "ci_upper": "{:.4f}",
                        }
                    ).background_gradient(subset=["p_value"], cmap="RdYlGn_r"),
                    use_container_width=True,
                )
                st.caption(
                    "HC3 heteroskedasticity-robust standard errors. "
                    "Dependent variable: next-day WTI % change."
                )
            else:
                st.info("Run python src/analysis/regression.py first.")
