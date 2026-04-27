import math
from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Market Screener v6", layout="wide")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_indicators(df: pd.DataFrame, bb_period=20, bb_std=2, rsi_period=14) -> pd.DataFrame:
    out = df.copy()
    out["BB_MID"] = out["Close"].rolling(bb_period).mean()
    out["BB_STD"] = out["Close"].rolling(bb_period).std()
    out["BB_UPPER"] = out["BB_MID"] + bb_std * out["BB_STD"]
    out["RSI"] = compute_rsi(out["Close"], rsi_period)
    return out


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    return df.resample(timeframe).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna()


def latest_signal(df: pd.DataFrame):
    if df.empty:
        return None
    row = df.iloc[-1]
    return {
        "Close": float(row["Close"]) if pd.notna(row["Close"]) else None,
        "BB_UPPER": float(row["BB_UPPER"]) if pd.notna(row["BB_UPPER"]) else None,
        "RSI": float(row["RSI"]) if pd.notna(row["RSI"]) else None,
    }


def evaluate_timeframe(sig, timeframe_enabled, bb_enabled, rsi_enabled, min_rsi):
    if not timeframe_enabled:
        return True, "Timeframe off"
    if not bb_enabled and not rsi_enabled:
        return True, "No active rules"
    if not sig:
        return False, "No data"

    checks = []
    labels = []

    if bb_enabled:
        bb_ok = sig["Close"] is not None and sig["BB_UPPER"] is not None and sig["Close"] >= sig["BB_UPPER"]
        checks.append(bb_ok)
        labels.append(f"BB={'Y' if bb_ok else 'N'}")

    if rsi_enabled:
        rsi_ok = sig["RSI"] is not None and sig["RSI"] >= min_rsi
        checks.append(rsi_ok)
        labels.append(f"RSI={'Y' if rsi_ok else 'N'}")

    return all(checks), ", ".join(labels)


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
    return sorted(df["Symbol"].unique().tolist()), dict(zip(df["Symbol"], df["GICS Sector"])), dict(zip(df["Symbol"], df["Security"]))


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
    df["Symbol"] = df[symbol_col].astype(str).str.strip().apply(lambda s: s if s.endswith((".NS", ".BO")) else f"{s}{suffix}")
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
    return sorted(df["Symbol"].unique().tolist()), dict(zip(df["Symbol"], df["Sector"])), dict(zip(df["Symbol"], df["Name"]))


@st.cache_data(ttl=3600)
def get_market_symbols_and_maps(market, india_exchange):
    if market == "US":
        return get_sp500_symbols_and_maps()
    return get_nifty500_symbols_and_maps(india_exchange)


@st.cache_data(ttl=3600, show_spinner=False)
def download_batch(symbols, lookback_period):
    return yf.download(
        tickers=symbols,
        period=lookback_period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )


def extract_symbol_df(batch_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if batch_df.empty:
        return pd.DataFrame()
    try:
        if isinstance(batch_df.columns, pd.MultiIndex):
            if symbol not in batch_df.columns.get_level_values(0):
                return pd.DataFrame()
            df = batch_df[symbol].copy()
        else:
            df = batch_df.copy()
        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in df.columns for col in required):
            return pd.DataFrame()
        df = df[required].dropna().copy()
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return pd.DataFrame()


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def calc_last_close_and_52w(df: pd.DataFrame):
    if df.empty:
        return None, None, None
    last_close = float(df["Close"].iloc[-1]) if pd.notna(df["Close"].iloc[-1]) else None
    one_year = df.last("365D")
    base = one_year if not one_year.empty else df.tail(252)
    high_52w = float(base["High"].max()) if not base.empty else None
    low_52w = float(base["Low"].min()) if not base.empty else None
    return last_close, high_52w, low_52w


def run_stock_screen(symbols, sector_map, name_map, lookback_period, bb_period, bb_std, rsi_period, min_rsi,
                     use_weekly, use_monthly, use_quarterly,
                     use_bb_weekly, use_bb_monthly, use_bb_quarterly,
                     use_rsi_weekly, use_rsi_monthly, use_rsi_quarterly,
                     batch_size=100, require_all_timeframes=True):
    results = []
    progress = st.progress(0, text="Starting stock scan...")
    total = len(symbols)
    done = 0
    total_batches = math.ceil(total / batch_size) if total else 0

    for batch_no, batch_symbols in enumerate(chunked(symbols, batch_size), start=1):
        progress.progress(min(done / total, 1.0) if total else 0, text=f"Batch {batch_no}/{total_batches}")
        batch_df = download_batch(tuple(batch_symbols), lookback_period)

        for symbol in batch_symbols:
            df = extract_symbol_df(batch_df, symbol)
            done += 1
            if df.empty:
                progress.progress(min(done / total, 1.0), text=f"{done}/{total} processed")
                continue

            last_close, high_52w, low_52w = calc_last_close_and_52w(df)
            dist_high = ((last_close / high_52w - 1) * 100) if last_close and high_52w else None
            dist_low = ((last_close / low_52w - 1) * 100) if last_close and low_52w else None

            weekly = add_indicators(resample_ohlcv(df, "W-FRI"), bb_period, bb_std, rsi_period) if use_weekly else pd.DataFrame()
            monthly = add_indicators(resample_ohlcv(df, "ME"), bb_period, bb_std, rsi_period) if use_monthly else pd.DataFrame()
            quarterly = add_indicators(resample_ohlcv(df, "QE"), bb_period, bb_std, rsi_period) if use_quarterly else pd.DataFrame()

            w = latest_signal(weekly) if use_weekly else None
            m = latest_signal(monthly) if use_monthly else None
            q = latest_signal(quarterly) if use_quarterly else None

            w_pass, w_state = evaluate_timeframe(w, use_weekly, use_bb_weekly, use_rsi_weekly, min_rsi)
            m_pass, m_state = evaluate_timeframe(m, use_monthly, use_bb_monthly, use_rsi_monthly, min_rsi)
            q_pass, q_state = evaluate_timeframe(q, use_quarterly, use_bb_quarterly, use_rsi_quarterly, min_rsi)

            active_results = []
            if use_weekly:
                active_results.append(w_pass)
            if use_monthly:
                active_results.append(m_pass)
            if use_quarterly:
                active_results.append(q_pass)

            final_pass = all(active_results) if require_all_timeframes else any(active_results)

            results.append({
                "Symbol": symbol,
                "Name": name_map.get(symbol, symbol),
                "Sector": sector_map.get(symbol, "Unknown"),
                "Last Close": round(last_close, 2) if last_close is not None else None,
                "52W High": round(high_52w, 2) if high_52w is not None else None,
                "52W Low": round(low_52w, 2) if low_52w is not None else None,
                "% From 52W High": round(dist_high, 2) if dist_high is not None else None,
                "% From 52W Low": round(dist_low, 2) if dist_low is not None else None,
                "W RSI": round(w["RSI"], 2) if w and w["RSI"] is not None else None,
                "M RSI": round(m["RSI"], 2) if m and m["RSI"] is not None else None,
                "Q RSI": round(q["RSI"], 2) if q and q["RSI"] is not None else None,
                "W BB Upper": round(w["BB_UPPER"], 2) if w and w["BB_UPPER"] is not None else None,
                "M BB Upper": round(m["BB_UPPER"], 2) if m and m["BB_UPPER"] is not None else None,
                "Q BB Upper": round(q["BB_UPPER"], 2) if q and q["BB_UPPER"] is not None else None,
                "W State": w_state,
                "M State": m_state,
                "Q State": q_state,
                "W Pass": w_pass,
                "M Pass": m_pass,
                "Q Pass": q_pass,
                "Final Pass": final_pass,
            })

            progress.progress(min(done / total, 1.0), text=f"{done}/{total} processed")

    progress.empty()
    all_df = pd.DataFrame(results)
    if all_df.empty:
        all_df = pd.DataFrame(columns=["Symbol", "Sector", "Final Pass"])
    matched_df = all_df[all_df["Final Pass"]].copy() if not all_df.empty else pd.DataFrame()
    return all_df, matched_df


def build_sector_rank(all_df, matched_df):
    if all_df.empty or "Sector" not in all_df.columns:
        return pd.DataFrame(columns=["Sector", "Sector Size", "Passing Stocks", "Pass Rate"])

    base = all_df[all_df["Sector"].notna()].copy()
    if base.empty:
        return pd.DataFrame(columns=["Sector", "Sector Size", "Passing Stocks", "Pass Rate"])

    sector_size = base.groupby("Sector", dropna=False).agg(**{"Sector Size": ("Symbol", "count")}).reset_index()
    if matched_df.empty:
        passing = pd.DataFrame(columns=["Sector", "Passing Stocks"])
    else:
        passing = matched_df[matched_df["Sector"].notna()].groupby("Sector", dropna=False).agg(**{"Passing Stocks": ("Symbol", "count")}).reset_index()

    sector_rank = sector_size.merge(passing, on="Sector", how="left")
    sector_rank["Passing Stocks"] = pd.to_numeric(sector_rank["Passing Stocks"], errors="coerce").fillna(0).astype(int)
    sector_rank["Sector Size"] = pd.to_numeric(sector_rank["Sector Size"], errors="coerce").fillna(0).astype(int)
    sector_rank["Pass Rate"] = ((sector_rank["Passing Stocks"] / sector_rank["Sector Size"]) * 100).fillna(0).round(1)
    sector_rank = sector_rank.sort_values(["Pass Rate", "Passing Stocks", "Sector Size", "Sector"], ascending=[False, False, False, True]).reset_index(drop=True)
    return sector_rank


def to_csv_bytes(df: pd.DataFrame):
    return df.to_csv(index=False).encode("utf-8")


st.title("Market Screener v6")
st.caption("US and India sector ranking from screened stocks.")

with st.sidebar:
    st.header("Settings")
    market = st.selectbox("Market", ["US", "INDIA"], index=0)
    india_exchange = st.selectbox("India exchange", ["NSE", "BSE"], index=0, disabled=(market != "INDIA"))

    st.subheader("Lookback")
    lookback_value = st.number_input("Lookback value", min_value=1, max_value=100, value=15, step=1)
    lookback_unit = st.selectbox("Lookback unit", ["y", "mo"], index=0)
    lookback_period = f"{int(lookback_value)}{lookback_unit}"

    batch_size = st.slider("Batch size", min_value=25, max_value=250, value=100, step=25)

    st.subheader("Indicator settings")
    rsi_period = st.number_input("RSI period", min_value=2, max_value=50, value=14)
    bb_period = st.number_input("BB period", min_value=5, max_value=100, value=20)
    bb_std = st.number_input("BB std dev", min_value=1.0, max_value=4.0, value=2.0, step=0.1)
    min_rsi = st.number_input("Min RSI", min_value=1.0, max_value=100.0, value=60.0, step=1.0)

    st.subheader("Timeframes")
    use_weekly = st.checkbox("Use Weekly", value=True)
    use_monthly = st.checkbox("Use Monthly", value=True)
    use_quarterly = st.checkbox("Use Quarterly", value=True)

    st.subheader("BB criteria")
    use_bb_weekly = st.checkbox("Weekly BB", value=True, disabled=not use_weekly)
    use_bb_monthly = st.checkbox("Monthly BB", value=True, disabled=not use_monthly)
    use_bb_quarterly = st.checkbox("Quarterly BB", value=True, disabled=not use_quarterly)

    st.subheader("RSI criteria")
    use_rsi_weekly = st.checkbox("Weekly RSI", value=True, disabled=not use_weekly)
    use_rsi_monthly = st.checkbox("Monthly RSI", value=True, disabled=not use_monthly)
    use_rsi_quarterly = st.checkbox("Quarterly RSI", value=True, disabled=not use_quarterly)

    st.subheader("Final combine rule")
    combine_mode = st.selectbox("Timeframe combine", ["All enabled timeframes", "Any enabled timeframe"], index=0)
    require_all_timeframes = combine_mode == "All enabled timeframes"

if not (use_weekly or use_monthly or use_quarterly):
    st.warning("Enable at least one timeframe.")
    st.stop()

active_any_rule = (
    (use_weekly and (use_bb_weekly or use_rsi_weekly)) or
    (use_monthly and (use_bb_monthly or use_rsi_monthly)) or
    (use_quarterly and (use_bb_quarterly or use_rsi_quarterly))
)
if not active_any_rule:
    st.warning("Enable at least one active rule. Example: Weekly RSI or Monthly BB.")
    st.stop()

symbols, sector_map, name_map = get_market_symbols_and_maps(market, india_exchange)
col1, col2, col3 = st.columns(3)
col1.metric("Universe size", len(symbols))
col2.metric("Market", market)
col3.metric("Combine mode", "ALL" if require_all_timeframes else "ANY")

run = st.button("Run Screener", type="primary")

if run:
    all_df, matched_df = run_stock_screen(
        symbols=symbols,
        sector_map=sector_map,
        name_map=name_map,
        lookback_period=lookback_period,
        bb_period=int(bb_period),
        bb_std=float(bb_std),
        rsi_period=int(rsi_period),
        min_rsi=float(min_rsi),
        use_weekly=use_weekly,
        use_monthly=use_monthly,
        use_quarterly=use_quarterly,
        use_bb_weekly=use_bb_weekly,
        use_bb_monthly=use_bb_monthly,
        use_bb_quarterly=use_bb_quarterly,
        use_rsi_weekly=use_rsi_weekly,
        use_rsi_monthly=use_rsi_monthly,
        use_rsi_quarterly=use_rsi_quarterly,
        batch_size=int(batch_size),
        require_all_timeframes=require_all_timeframes,
    )

    st.success(f"Stock matches: {len(matched_df)} / {len(all_df)}")
    sector_rank_df = build_sector_rank(all_df, matched_df)

    if not sector_rank_df.empty:
        sector_options = ["All sectors"] + sector_rank_df["Sector"].astype(str).tolist()
    else:
        sector_options = ["All sectors"]

    selected_sector = st.selectbox("Filter matched stocks by sector", sector_options, index=0)
    filtered_matched_df = matched_df.copy()
    if selected_sector != "All sectors" and not filtered_matched_df.empty and "Sector" in filtered_matched_df.columns:
        filtered_matched_df = filtered_matched_df[filtered_matched_df["Sector"] == selected_sector].copy()

    tab1, tab2, tab3 = st.tabs(["Matched Stocks", "Sector Trend", "All Stocks"])

    with tab1:
        show_cols = [
            "Symbol", "Name", "Sector", "Last Close", "52W High", "52W Low",
            "% From 52W High", "% From 52W Low",
            "W RSI", "M RSI", "Q RSI",
            "W BB Upper", "M BB Upper", "Q BB Upper",
            "W State", "M State", "Q State"
        ]
        safe_cols = [c for c in show_cols if c in filtered_matched_df.columns]
        st.dataframe(filtered_matched_df[safe_cols] if not filtered_matched_df.empty else filtered_matched_df, use_container_width=True, height=560)
        st.download_button("Download matched stocks CSV", data=to_csv_bytes(filtered_matched_df), file_name="matched_stocks_filtered.csv", mime="text/csv")

    with tab2:
        if sector_rank_df.empty:
            st.info("No sector trend data available.")
        else:
            chart_df = sector_rank_df.copy()
            chart_df["Sector"] = chart_df["Sector"].astype(str)
            chart_df["Pass Rate"] = pd.to_numeric(chart_df["Pass Rate"], errors="coerce").fillna(0.0)
            chart_df["Passing Stocks"] = pd.to_numeric(chart_df["Passing Stocks"], errors="coerce").fillna(0).astype(int)
            chart_df["Sector Size"] = pd.to_numeric(chart_df["Sector Size"], errors="coerce").fillna(0).astype(int)
            chart_df["Label"] = chart_df.apply(lambda r: f"{r['Pass Rate']:.1f}% ({int(r['Passing Stocks'])}/{int(r['Sector Size'])})", axis=1)
            chart_df = chart_df.sort_values(["Pass Rate", "Passing Stocks", "Sector Size", "Sector"], ascending=[True, True, True, False]).copy()

            fig = px.bar(
                chart_df,
                x="Pass Rate",
                y="Sector",
                orientation="h",
                text="Label",
                color_discrete_sequence=["#2563eb"],
                hover_data={
                    "Sector Size": True,
                    "Passing Stocks": True,
                    "Pass Rate": True,
                    "Label": False,
                },
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(
                title=f"{market} sector ranking from screened stocks",
                xaxis_title="Pass %",
                yaxis_title="Sector",
                height=max(520, 28 * len(chart_df) + 180),
                showlegend=False,
                margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            display_cols = ["Sector", "Sector Size", "Passing Stocks", "Pass Rate"]
            safe_cols = [c for c in display_cols if c in sector_rank_df.columns]
            st.dataframe(sector_rank_df[safe_cols], use_container_width=True, height=340)
            st.caption("Graph order follows sector ranking. Bar length = sector pass rate from screened stocks. Pass rate = passing stocks / sector size.")
            st.download_button("Download sector ranking CSV", data=to_csv_bytes(sector_rank_df), file_name="sector_ranking.csv", mime="text/csv")

    with tab3:
        st.dataframe(all_df, use_container_width=True, height=560)
        st.download_button("Download all stock results CSV", data=to_csv_bytes(all_df), file_name="all_stock_results.csv", mime="text/csv")
