"""Data retrieval and timeframe resampling.

The 4h timeframe is synthesized from 1h bars (yfinance limit ~730d).
All other TFs come from the daily download, so we only ever issue at most
two batch downloads per run.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd
import streamlit as st
import yfinance as yf

# yfinance offset alias per timeframe label
TF_RESAMPLE = {
    "4h": "4h",     # synthesized from 1h source
    "D":  None,     # daily source already
    "W":  "W-FRI",
    "M":  "ME",
    "Q":  "QE",
}

REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]


@st.cache_data(ttl=1800, show_spinner=False)
def download_daily(symbols: tuple, lookback_period: str) -> pd.DataFrame:
    return yf.download(
        tickers=list(symbols),
        period=lookback_period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def download_hourly(symbols: tuple, period: str = "720d") -> pd.DataFrame:
    return yf.download(
        tickers=list(symbols),
        period=period,
        interval="60m",
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )


def extract_symbol_df(batch_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    try:
        if isinstance(batch_df.columns, pd.MultiIndex):
            if symbol not in batch_df.columns.get_level_values(0):
                return pd.DataFrame()
            df = batch_df[symbol].copy()
        else:
            df = batch_df.copy()
        if not all(c in df.columns for c in REQUIRED_COLS):
            return pd.DataFrame()
        df = df[REQUIRED_COLS].dropna().copy()
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return pd.DataFrame()


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty or rule is None:
        return df
    return df.resample(rule).agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum",
    }).dropna()


def build_tf_frames(daily_df: pd.DataFrame, hourly_df: pd.DataFrame, timeframes: Iterable[str]) -> dict:
    """Return dict[tf -> ohlcv df] for the requested set of timeframes."""
    out: dict = {}
    for tf in timeframes:
        if tf == "4h":
            out[tf] = resample_ohlcv(hourly_df, "4h") if not hourly_df.empty else pd.DataFrame()
        elif tf == "D":
            out[tf] = daily_df.copy()
        else:
            out[tf] = resample_ohlcv(daily_df, TF_RESAMPLE[tf])
    return out


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def calc_last_close_and_52w(df: pd.DataFrame):
    if df.empty:
        return None, None, None
    last_close = float(df["Close"].iloc[-1]) if pd.notna(df["Close"].iloc[-1]) else None
    cutoff = df.index.max() - pd.Timedelta(days=365)
    one_year = df[df.index >= cutoff]
    base = one_year if not one_year.empty else df.tail(252)
    high_52w = float(base["High"].max()) if not base.empty else None
    low_52w = float(base["Low"].min()) if not base.empty else None
    return last_close, high_52w, low_52w
