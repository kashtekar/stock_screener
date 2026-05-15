"""Stock universe loaders (S&P 500, Nifty 500). Lifted from v6 with no behavior change."""
from io import StringIO

import pandas as pd
import requests
import streamlit as st


@st.cache_data(ttl=3600)
def get_sp500_table():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"}
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    df = pd.read_html(StringIO(r.text))[0].copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    df["GICS Sector"] = df["GICS Sector"].astype(str).str.strip()
    return df[["Symbol", "Security", "GICS Sector"]]


@st.cache_data(ttl=3600)
def get_sp500_symbols_and_maps():
    df = get_sp500_table()
    return (
        sorted(df["Symbol"].unique().tolist()),
        dict(zip(df["Symbol"], df["GICS Sector"])),
        dict(zip(df["Symbol"], df["Security"])),
    )


@st.cache_data(ttl=3600)
def get_nifty500_table(exchange="NSE"):
    csv_url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.nseindia.com/",
    }
    r = requests.get(csv_url, headers=headers, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text)).copy()
    cols = {c.lower().strip(): c for c in df.columns}
    symbol_col = cols.get("symbol", df.columns[0])
    name_col = cols.get("company name", cols.get("company_name", None))
    industry_col = cols.get("industry", None)
    sector_col = cols.get("sector", None)
    macro_col = cols.get("macro economic sector", None)

    suffix = ".NS" if exchange.upper() == "NSE" else ".BO"
    df["Symbol"] = df[symbol_col].astype(str).str.strip().apply(
        lambda s: s if s.endswith((".NS", ".BO")) else f"{s}{suffix}"
    )
    df["Name"] = df[name_col].astype(str).str.strip() if name_col else df["Symbol"]

    if sector_col and df[sector_col].notna().any():
        df["Sector"] = df[sector_col].astype(str).str.strip()
    elif macro_col and df[macro_col].notna().any():
        df["Sector"] = df[macro_col].astype(str).str.strip()
    elif industry_col and df[industry_col].notna().any():
        df["Sector"] = df[industry_col].astype(str).str.strip()
    else:
        df["Sector"] = "Unknown"

    return df[["Symbol", "Name", "Sector"]]


@st.cache_data(ttl=3600)
def get_nifty500_symbols_and_maps(exchange="NSE"):
    df = get_nifty500_table(exchange)
    return (
        sorted(df["Symbol"].unique().tolist()),
        dict(zip(df["Symbol"], df["Sector"])),
        dict(zip(df["Symbol"], df["Name"])),
    )


def get_market_symbols_and_maps(market: str, india_exchange: str):
    if market == "US":
        return get_sp500_symbols_and_maps()
    return get_nifty500_symbols_and_maps(india_exchange)
