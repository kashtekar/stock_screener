"""Streamlit widgets that build a list[Rule] from the user's choices.

Each indicator block is rendered independently, so adding a new indicator only
requires another small `render_*` function and an entry in `RULE_BUILDERS`.
"""
from __future__ import annotations

import streamlit as st

from .rules import Rule

TIMEFRAMES = ["4h", "D", "W", "M", "Q"]


# ---------------- helpers ----------------

def _multi_tf(label: str, key: str, default: list[str]) -> list[str]:
    return st.multiselect(label, TIMEFRAMES, default=default, key=key)


# ---------------- RSI ----------------

def render_rsi(prefix: str = "rsi") -> list[Rule]:
    with st.expander("RSI", expanded=True):
        enabled = st.checkbox("Use RSI", value=True, key=f"{prefix}_en")
        if not enabled:
            return []
        tfs = _multi_tf("Timeframes", f"{prefix}_tfs", ["W", "M"])
        length = st.number_input("Length", 2, 100, 14, key=f"{prefix}_len")
        operator = st.selectbox("Operator", [">=", "<=", ">", "<", "cross_above", "cross_below"], key=f"{prefix}_op")
        threshold = st.number_input("Threshold", 0.0, 100.0, 60.0, step=1.0, key=f"{prefix}_thr")
        required = st.checkbox("Required", value=True, key=f"{prefix}_req")
        weight = st.number_input("Weight (when optional)", 0.0, 10.0, 1.0, 0.5, key=f"{prefix}_w")
        max_age = st.number_input("Max signal age (bars)", 0, 20, 1, key=f"{prefix}_age") if operator.startswith("cross") else None

    rules = []
    kind = "event" if operator.startswith("cross") else "state"
    for tf in tfs:
        rules.append(Rule(
            id=f"rsi_{tf}_{operator}_{threshold}_{length}",
            indicator="rsi", timeframe=tf, kind=kind, operator=operator,
            params={"length": int(length)}, rhs=float(threshold),
            required=required, weight=float(weight), family="momentum",
            max_age_bars=int(max_age) if max_age is not None else None,
            label=f"RSI({length}) {operator} {threshold} on {tf}",
        ))
    return rules


# ---------------- MACD ----------------

def render_macd(prefix: str = "macd") -> list[Rule]:
    with st.expander("MACD (12/26/9)", expanded=False):
        enabled = st.checkbox("Use MACD", value=False, key=f"{prefix}_en")
        if not enabled:
            return []
        tfs = _multi_tf("Timeframes", f"{prefix}_tfs", ["D"])
        signal_type = st.selectbox(
            "Signal",
            ["bullish signal-line cross", "bearish signal-line cross",
             "zero-line cross up", "zero-line cross down"],
            key=f"{prefix}_sig",
        )
        required = st.checkbox("Required", value=False, key=f"{prefix}_req")
        weight = st.number_input("Weight", 0.0, 10.0, 2.0, 0.5, key=f"{prefix}_w")
        max_age = st.number_input("Max signal age (bars)", 0, 20, 2, key=f"{prefix}_age")

    rules = []
    for tf in tfs:
        if signal_type == "bullish signal-line cross":
            rule = Rule(
                id=f"macd_{tf}_bull",
                indicator="macd", timeframe=tf, kind="event", operator="cross_above",
                params={"field": "macd"},
                rhs={"indicator": "macd", "params": {}, "field": "signal"},
                required=required, weight=float(weight), family="momentum",
                max_age_bars=int(max_age),
                label=f"MACD bull cross on {tf}",
            )
        elif signal_type == "bearish signal-line cross":
            rule = Rule(
                id=f"macd_{tf}_bear",
                indicator="macd", timeframe=tf, kind="event", operator="cross_below",
                params={"field": "macd"},
                rhs={"indicator": "macd", "params": {}, "field": "signal"},
                required=required, weight=float(weight), family="momentum",
                max_age_bars=int(max_age),
                label=f"MACD bear cross on {tf}",
            )
        elif signal_type == "zero-line cross up":
            rule = Rule(
                id=f"macd_{tf}_zup",
                indicator="macd", timeframe=tf, kind="event", operator="cross_above",
                params={"field": "macd"}, rhs=0.0,
                required=required, weight=float(weight), family="momentum",
                max_age_bars=int(max_age),
                label=f"MACD zero cross up on {tf}",
            )
        else:
            rule = Rule(
                id=f"macd_{tf}_zdn",
                indicator="macd", timeframe=tf, kind="event", operator="cross_below",
                params={"field": "macd"}, rhs=0.0,
                required=required, weight=float(weight), family="momentum",
                max_age_bars=int(max_age),
                label=f"MACD zero cross down on {tf}",
            )
        rules.append(rule)
    return rules


# ---------------- EMA (1-3 EMAs, pair or chain) ----------------

def render_ema(prefix: str = "ema") -> list[Rule]:
    with st.expander("EMA (up to 3)", expanded=False):
        enabled = st.checkbox("Use EMA", value=False, key=f"{prefix}_en")
        if not enabled:
            return []
        tfs = _multi_tf("Timeframes", f"{prefix}_tfs", ["D"])
        n = st.selectbox("How many EMAs", [2, 3], key=f"{prefix}_n")
        cols = st.columns(int(n))
        lengths = []
        defaults = [10, 20, 50]
        for i in range(int(n)):
            lengths.append(int(cols[i].number_input(f"EMA{i+1}", 2, 400, defaults[i], key=f"{prefix}_L{i}")))

        if int(n) == 2:
            relation = st.selectbox(
                "Relation",
                ["EMA1 > EMA2", "EMA1 < EMA2", "EMA1 crosses above EMA2", "EMA1 crosses below EMA2"],
                key=f"{prefix}_rel2",
            )
        else:
            relation = st.selectbox(
                "Relation", ["EMA1 > EMA2 > EMA3", "EMA1 < EMA2 < EMA3"], key=f"{prefix}_rel3",
            )

        required = st.checkbox("Required", value=True, key=f"{prefix}_req")
        weight = st.number_input("Weight", 0.0, 10.0, 1.5, 0.5, key=f"{prefix}_w")
        max_age = st.number_input("Max signal age (bars)", 0, 20, 1, key=f"{prefix}_age") if "crosses" in relation else None

    rules = []
    for tf in tfs:
        if int(n) == 2:
            l1, l2 = lengths
            if relation == "EMA1 > EMA2":
                rules.append(Rule(
                    id=f"ema_{tf}_{l1}_gt_{l2}",
                    indicator="ema", timeframe=tf, kind="state", operator=">",
                    params={"length": l1},
                    rhs={"indicator": "ema", "params": {"length": l2}},
                    required=required, weight=float(weight), family="trend",
                    label=f"EMA{l1} > EMA{l2} on {tf}",
                ))
            elif relation == "EMA1 < EMA2":
                rules.append(Rule(
                    id=f"ema_{tf}_{l1}_lt_{l2}",
                    indicator="ema", timeframe=tf, kind="state", operator="<",
                    params={"length": l1},
                    rhs={"indicator": "ema", "params": {"length": l2}},
                    required=required, weight=float(weight), family="trend",
                    label=f"EMA{l1} < EMA{l2} on {tf}",
                ))
            elif relation == "EMA1 crosses above EMA2":
                rules.append(Rule(
                    id=f"ema_{tf}_{l1}_xa_{l2}",
                    indicator="ema", timeframe=tf, kind="event", operator="cross_above",
                    params={"length": l1},
                    rhs={"indicator": "ema", "params": {"length": l2}},
                    required=required, weight=float(weight), family="trend",
                    max_age_bars=int(max_age) if max_age is not None else 1,
                    label=f"EMA{l1} cross above EMA{l2} on {tf}",
                ))
            else:
                rules.append(Rule(
                    id=f"ema_{tf}_{l1}_xb_{l2}",
                    indicator="ema", timeframe=tf, kind="event", operator="cross_below",
                    params={"length": l1},
                    rhs={"indicator": "ema", "params": {"length": l2}},
                    required=required, weight=float(weight), family="trend",
                    max_age_bars=int(max_age) if max_age is not None else 1,
                    label=f"EMA{l1} cross below EMA{l2} on {tf}",
                ))
        else:
            op = ">" if "EMA1 > EMA2 > EMA3" in relation else "<"
            rules.append(Rule(
                id=f"ema_chain_{tf}_{'_'.join(map(str, lengths))}_{op}",
                indicator="ema_chain", timeframe=tf, kind="state", operator=op,
                params={"lengths": lengths},
                required=required, weight=float(weight), family="trend",
                label=f"EMA chain {' '.join(f'{l}{op}' for l in lengths[:-1])} {lengths[-1]} on {tf}",
            ))
    return rules


# ---------------- Bollinger Bands ----------------

def render_bb(prefix: str = "bb") -> list[Rule]:
    with st.expander("Bollinger Bands", expanded=True):
        enabled = st.checkbox("Use BB", value=True, key=f"{prefix}_en")
        if not enabled:
            return []
        tfs = _multi_tf("Timeframes", f"{prefix}_tfs", ["W", "M"])
        length = st.number_input("Length", 5, 100, 20, key=f"{prefix}_len")
        std = st.number_input("Std dev", 1.0, 4.0, 2.0, 0.1, key=f"{prefix}_std")
        condition = st.selectbox(
            "Condition",
            ["close >= upper", "close <= basis", "close <= lower",
             "close cross_above upper", "close cross_below lower"],
            key=f"{prefix}_cond",
        )
        required = st.checkbox("Required", value=True, key=f"{prefix}_req")
        weight = st.number_input("Weight", 0.0, 10.0, 1.5, 0.5, key=f"{prefix}_w")
        max_age = st.number_input("Max signal age (bars)", 0, 20, 1, key=f"{prefix}_age") if "cross" in condition else None

    band_map = {
        "close >= upper": ("state", ">=", "upper"),
        "close <= basis": ("state", "<=", "basis"),
        "close <= lower": ("state", "<=", "lower"),
        "close cross_above upper": ("event", "cross_above", "upper"),
        "close cross_below lower": ("event", "cross_below", "lower"),
    }
    kind, op, band = band_map[condition]

    rules = []
    for tf in tfs:
        rules.append(Rule(
            id=f"bb_{tf}_{op}_{band}_{length}_{std}",
            indicator="price", timeframe=tf, kind=kind, operator=op,
            params={},
            rhs={"indicator": "bb", "params": {"length": int(length), "std": float(std)}, "field": band},
            required=required, weight=float(weight), family="volatility",
            max_age_bars=int(max_age) if max_age is not None else None,
            label=f"close {op} BB.{band}({length},{std}) on {tf}",
        ))
    return rules


# ---------------- Liquidity ----------------

def render_liquidity(prefix: str = "liq") -> list[Rule]:
    with st.expander("Liquidity filter", expanded=False):
        enabled = st.checkbox("Use liquidity filter", value=True, key=f"{prefix}_en")
        if not enabled:
            return []
        length = st.number_input("Avg window (days)", 5, 100, 20, key=f"{prefix}_len")
        min_dollar = st.number_input("Min avg traded value (USD/INR-equiv)", 0.0, 1e12, 1_000_000.0,
                                     step=100_000.0, format="%.0f", key=f"{prefix}_min")
    return [Rule(
        id=f"liq_{length}_{min_dollar}",
        indicator="liquidity", timeframe="D", kind="state", operator=">=",
        params={"length": int(length)}, rhs=float(min_dollar),
        required=True, weight=0.0, family="liquidity",
        label=f"AvgDollarVol({length}) >= {min_dollar:,.0f}",
    )]


RULE_BUILDERS = [render_rsi, render_macd, render_ema, render_bb, render_liquidity]


def render_all_rule_builders() -> list[Rule]:
    rules: list[Rule] = []
    for fn in RULE_BUILDERS:
        rules.extend(fn())
    return rules
