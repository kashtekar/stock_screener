"""Rule-engine screener app (v7).

Run:  streamlit run streamlit_screener_v7.py

Architecture: see screener/ package. UI -> rules -> engine -> scoring -> table.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from screener.data import (
    build_tf_frames,
    calc_last_close_and_52w,
    chunked,
    download_daily,
    download_hourly,
    extract_symbol_df,
)
from screener.engine import evaluate_rules
from screener.presets import apply_mode
from screener.rules import Rule, collect_timeframes
from screener.scoring import aggregate
from screener.ui import render_all_rule_builders
from screener.universe import get_market_symbols_and_maps

st.set_page_config(page_title="Market Screener v7 (Rule Engine)", layout="wide")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------
# Sidebar: market + universe + mode + lookback
# ----------------------------------------------------------------------

with st.sidebar:
    st.header("Universe & data")
    market = st.selectbox("Market", ["US", "INDIA"], index=0)
    india_exchange = st.selectbox("India exchange", ["NSE", "BSE"], index=0, disabled=(market != "INDIA"))

    st.subheader("Lookback (data depth)")
    lookback_value = st.number_input("Lookback value", 1, 100, 15)
    lookback_unit = st.selectbox("Lookback unit", ["y", "mo"], index=0)
    lookback_period = f"{int(lookback_value)}{lookback_unit}"
    use_max = st.checkbox("Use max available", value=False)
    if use_max:
        lookback_period = "max"

    batch_size = st.slider("Batch size", 25, 250, 100, 25)

    st.subheader("Mode")
    mode_name = st.selectbox("Confirmation mode", ["early", "balanced", "strict"], index=1,
                             help="early=looser ages; balanced=defaults; strict=tighter + score gate")

    st.subheader("Output")
    show_csv = st.checkbox("Enable CSV export", value=True)
    sort_by_score = st.checkbox("Sort matched by score (desc)", value=True)


# ----------------------------------------------------------------------
# Main: rule builder
# ----------------------------------------------------------------------

st.title("Market Screener v7 — Rule Engine")
st.caption("Configure indicators as composable rules with required/optional gates and scoring.")

with st.container():
    st.subheader("Rule builder")
    rules = render_all_rule_builders()

if not rules:
    st.warning("Add at least one rule to run the screener.")
    st.stop()

needs_4h = any(r.timeframe == "4h" for r in rules)

with st.expander("Active rules", expanded=False):
    st.json([{
        "id": r.id, "indicator": r.indicator, "tf": r.timeframe, "kind": r.kind,
        "op": r.operator, "params": r.params, "rhs": r.rhs,
        "required": r.required, "weight": r.weight, "family": r.family,
        "max_age_bars": r.max_age_bars, "label": r.label,
    } for r in rules])

symbols, sector_map, name_map = get_market_symbols_and_maps(market, india_exchange)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Universe size", len(symbols))
c2.metric("Market", market)
c3.metric("Mode", mode_name)
c4.metric("Rules", len(rules))


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------

def screen(symbols, sector_map, name_map, rules, mode_name, lookback_period, batch_size, needs_4h):
    rules_eff, min_score = apply_mode(rules, mode_name)
    timeframes = collect_timeframes(rules_eff)

    progress = st.progress(0, text="Starting scan...")
    total = len(symbols)
    done = 0
    total_batches = math.ceil(total / batch_size) if total else 0

    rows = []

    for batch_no, batch in enumerate(chunked(symbols, batch_size), start=1):
        progress.progress(min(done / total, 1.0) if total else 0, text=f"Batch {batch_no}/{total_batches}")
        daily_batch = download_daily(tuple(batch), lookback_period)
        hourly_batch = download_hourly(tuple(batch)) if needs_4h else pd.DataFrame()

        for symbol in batch:
            done += 1
            daily_df = extract_symbol_df(daily_batch, symbol)
            if daily_df.empty:
                progress.progress(min(done / total, 1.0), text=f"{done}/{total}")
                continue

            hourly_df = extract_symbol_df(hourly_batch, symbol) if needs_4h else pd.DataFrame()
            tf_frames = build_tf_frames(daily_df, hourly_df, timeframes)

            results = evaluate_rules(rules_eff, tf_frames)
            outcome = aggregate(rules_eff, results)
            last_close, hi52, lo52 = calc_last_close_and_52w(daily_df)

            row = {
                "Symbol": symbol,
                "Name": name_map.get(symbol, symbol),
                "Sector": sector_map.get(symbol, "Unknown"),
                "Last Close": round(last_close, 2) if last_close else None,
                "52W High": round(hi52, 2) if hi52 else None,
                "52W Low": round(lo52, 2) if lo52 else None,
                "% From 52W High": round((last_close / hi52 - 1) * 100, 2) if last_close and hi52 else None,
                "% From 52W Low": round((last_close / lo52 - 1) * 100, 2) if last_close and lo52 else None,
                "Score": outcome.score,
                "Required": f"{outcome.required_passed}/{outcome.required_total}",
                "Optional": f"{outcome.optional_passed}/{outcome.optional_total}",
                "Pass": outcome.passed and outcome.score >= min_score,
            }
            for r in rules_eff:
                rr = outcome.detail[r.id]
                tag = f"{r.indicator}.{r.timeframe}.{r.id.split('_', 2)[-1][:18]}"
                row[tag] = ("Y" if rr.passed else "N") + (f"@{rr.age_bars}" if rr.age_bars is not None else "")
            rows.append(row)
            progress.progress(min(done / total, 1.0), text=f"{done}/{total}")

    progress.empty()
    all_df = pd.DataFrame(rows)
    matched_df = all_df[all_df["Pass"]].copy() if not all_df.empty else all_df
    return all_df, matched_df


def build_sector_rank(all_df: pd.DataFrame, matched_df: pd.DataFrame) -> pd.DataFrame:
    if all_df.empty:
        return pd.DataFrame(columns=["Sector", "Sector Size", "Passing Stocks", "Pass Rate"])
    base = all_df[all_df["Sector"].notna()]
    sector_size = base.groupby("Sector").agg(**{"Sector Size": ("Symbol", "count")}).reset_index()
    if matched_df.empty:
        passing = pd.DataFrame(columns=["Sector", "Passing Stocks"])
    else:
        passing = matched_df.groupby("Sector").agg(**{"Passing Stocks": ("Symbol", "count")}).reset_index()
    out = sector_size.merge(passing, on="Sector", how="left")
    out["Passing Stocks"] = pd.to_numeric(out["Passing Stocks"], errors="coerce").fillna(0).astype(int)
    out["Pass Rate"] = ((out["Passing Stocks"] / out["Sector Size"]) * 100).round(1)
    return out.sort_values(["Pass Rate", "Passing Stocks", "Sector"], ascending=[False, False, True]).reset_index(drop=True)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


run = st.button("Run Screener", type="primary")

if run:
    all_df, matched_df = screen(symbols, sector_map, name_map, rules, mode_name, lookback_period, int(batch_size), needs_4h)
    if sort_by_score and not matched_df.empty:
        matched_df = matched_df.sort_values(["Score", "Symbol"], ascending=[False, True]).reset_index(drop=True)

    st.success(f"Matches: {len(matched_df)} / {len(all_df)}")
    sector_rank_df = build_sector_rank(all_df, matched_df)

    sector_options = ["All sectors"] + (sector_rank_df["Sector"].astype(str).tolist() if not sector_rank_df.empty else [])
    selected_sector = st.selectbox("Filter matched by sector", sector_options, index=0)
    filtered = matched_df.copy()
    if selected_sector != "All sectors" and not filtered.empty:
        filtered = filtered[filtered["Sector"] == selected_sector]

    tab1, tab2, tab3 = st.tabs(["Matched Stocks", "Sector Trend", "All Stocks"])

    with tab1:
        st.dataframe(filtered, use_container_width=True, height=560)
        if show_csv:
            st.download_button("Download matched CSV", to_csv_bytes(filtered),
                               file_name="matched_stocks.csv", mime="text/csv")

    with tab2:
        if sector_rank_df.empty:
            st.info("No sector data.")
        else:
            chart_df = sector_rank_df.copy()
            chart_df["Label"] = chart_df.apply(
                lambda r: f"{r['Pass Rate']:.1f}% ({int(r['Passing Stocks'])}/{int(r['Sector Size'])})", axis=1)
            chart_df = chart_df.sort_values("Pass Rate")
            fig = px.bar(chart_df, x="Pass Rate", y="Sector", orientation="h", text="Label",
                         color_discrete_sequence=["#2563eb"])
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(height=max(520, 28 * len(chart_df) + 180), showlegend=False,
                              margin=dict(l=20, r=20, t=60, b=20),
                              title=f"{market} sector ranking from screened stocks",
                              xaxis_title="Pass %", yaxis_title="Sector")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(sector_rank_df, use_container_width=True, height=340)
            if show_csv:
                st.download_button("Download sector ranking CSV", to_csv_bytes(sector_rank_df),
                                   file_name="sector_ranking.csv", mime="text/csv")

    with tab3:
        st.dataframe(all_df, use_container_width=True, height=560)
        if show_csv:
            st.download_button("Download all CSV", to_csv_bytes(all_df),
                               file_name="all_stocks.csv", mime="text/csv")
