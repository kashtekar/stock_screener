"""Unit tests for the screener rule engine. Synthetic data only — no network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screener import indicators as ind
from screener.engine import evaluate_rules
from screener.presets import apply_mode
from screener.rules import Rule
from screener.scoring import aggregate


# ---------------- helpers ----------------

def make_ohlcv(closes, start="2024-01-01", freq="D") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=len(closes), freq=freq)
    closes = np.asarray(closes, dtype=float)
    df = pd.DataFrame({
        "Open":  closes,
        "High":  closes * 1.01,
        "Low":   closes * 0.99,
        "Close": closes,
        "Volume": np.full(len(closes), 1_000_000.0),
    }, index=idx)
    return df


# ---------------- indicators ----------------

def test_rsi_extremes():
    rising = ind.rsi(pd.Series(np.linspace(10, 110, 200)), length=14).iloc[-1]
    falling = ind.rsi(pd.Series(np.linspace(110, 10, 200)), length=14).iloc[-1]
    assert rising > 95
    assert falling < 5


def test_ema_matches_pandas_ewm():
    s = pd.Series(np.arange(100, dtype=float))
    expected = s.ewm(span=10, adjust=False, min_periods=10).mean().iloc[-1]
    assert ind.ema(s, 10).iloc[-1] == pytest.approx(expected)


def test_macd_components():
    s = pd.Series(np.linspace(1, 100, 200))
    m = ind.macd(s)
    assert {"macd", "signal", "hist"} <= set(m.columns)
    # rising series -> MACD line above signal late in series
    assert m["macd"].iloc[-1] > m["signal"].iloc[-1]


def test_bollinger_band_ordering():
    s = pd.Series(np.random.RandomState(0).randn(200).cumsum() + 100)
    bb = ind.bollinger(s, 20, 2.0)
    last = bb.dropna().iloc[-1]
    assert last["lower"] < last["basis"] < last["upper"]


# ---------------- engine: state ops ----------------

def test_state_rsi_threshold_pass():
    df = make_ohlcv(np.linspace(10, 110, 200))
    rule = Rule(id="rsi_pass", indicator="rsi", timeframe="D", kind="state",
                operator=">=", params={"length": 14}, rhs=60.0)
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is True
    assert res.value > 60


def test_state_rsi_threshold_fail():
    df = make_ohlcv(np.linspace(110, 10, 200))
    rule = Rule(id="rsi_fail", indicator="rsi", timeframe="D", kind="state",
                operator=">=", params={"length": 14}, rhs=60.0)
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is False


def test_price_vs_bb_upper_state():
    # build a series where last close clearly exceeds the rolling upper band.
    # Flat then a sharp spike on the final bar -> rolling std is small,
    # so price >> basis + 2*std.
    closes = np.concatenate([np.full(60, 100.0), np.full(19, 100.0), [500.0]])
    df = make_ohlcv(closes)
    rule = Rule(id="bb_break", indicator="price", timeframe="D", kind="state",
                operator=">=", params={},
                rhs={"indicator": "bb", "params": {"length": 20, "std": 2.0}, "field": "upper"})
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is True


# ---------------- engine: event ops ----------------

def test_macd_bullish_cross_event():
    # V-shaped series -> MACD line crosses above signal somewhere late
    closes = np.concatenate([np.linspace(100, 50, 80), np.linspace(50, 150, 80)])
    df = make_ohlcv(closes)
    rule = Rule(id="macd_x", indicator="macd", timeframe="D", kind="event",
                operator="cross_above", params={"field": "macd"},
                rhs={"indicator": "macd", "params": {}, "field": "signal"},
                max_age_bars=80)
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is True
    assert res.age_bars is not None and res.age_bars >= 0


def test_event_age_window_excludes_old_cross():
    # cross happens early, then long flat -> with max_age=2 should fail
    closes = np.concatenate([np.linspace(100, 50, 80), np.linspace(50, 150, 30), np.full(120, 150.0)])
    df = make_ohlcv(closes)
    rule = Rule(id="macd_old", indicator="macd", timeframe="D", kind="event",
                operator="cross_above", params={"field": "macd"},
                rhs={"indicator": "macd", "params": {}, "field": "signal"},
                max_age_bars=2)
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is False


def test_rsi_cross_above_threshold_event():
    # RSI rises through 50 around the V — should detect cross_above 50
    closes = np.concatenate([np.linspace(100, 50, 50), np.linspace(50, 200, 100)])
    df = make_ohlcv(closes)
    rule = Rule(id="rsi_x50", indicator="rsi", timeframe="D", kind="event",
                operator="cross_above", params={"length": 14}, rhs=50.0,
                max_age_bars=120)
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is True


# ---------------- engine: ema chain ----------------

def test_ema_chain_uptrend():
    closes = np.linspace(50, 200, 300)
    df = make_ohlcv(closes)
    rule = Rule(id="chain_up", indicator="ema_chain", timeframe="D", kind="state",
                operator=">", params={"lengths": [10, 20, 50]})
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is True


def test_ema_chain_downtrend():
    closes = np.linspace(200, 50, 300)
    df = make_ohlcv(closes)
    rule = Rule(id="chain_dn", indicator="ema_chain", timeframe="D", kind="state",
                operator="<", params={"lengths": [10, 20, 50]})
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is True


def test_ema_chain_uptrend_fails_in_downtrend():
    closes = np.linspace(200, 50, 300)
    df = make_ohlcv(closes)
    rule = Rule(id="chain_up_fail", indicator="ema_chain", timeframe="D", kind="state",
                operator=">", params={"lengths": [10, 20, 50]})
    [res] = evaluate_rules([rule], {"D": df})
    assert res.passed is False


# ---------------- engine: missing data ----------------

def test_no_data_for_timeframe():
    rule = Rule(id="absent", indicator="rsi", timeframe="W", kind="state",
                operator=">=", params={"length": 14}, rhs=50.0)
    [res] = evaluate_rules([rule], {"D": make_ohlcv(np.linspace(1, 2, 20))})
    assert res.passed is False
    assert "no data" in res.reason


# ---------------- scoring: gate + family cap ----------------

def test_aggregate_required_gate():
    rules = [
        Rule(id="r1", indicator="rsi", timeframe="D", kind="state", operator=">=",
             params={"length": 14}, rhs=50.0, required=True),
        # RSI is bounded 0..100, so >= 999 is unreachable.
        Rule(id="r2", indicator="rsi", timeframe="D", kind="state", operator=">=",
             params={"length": 14}, rhs=999.0, required=True),
    ]
    df = make_ohlcv(np.linspace(10, 110, 200))
    results = evaluate_rules(rules, {"D": df})
    out = aggregate(rules, results)
    # r1 passes, r2 cannot -> required AND gate must fail
    assert out.passed is False


def test_family_cap_caps_redundant_optional_rules():
    # Two passing optional rules in same family with weights 2 and 2.
    # Family contribution = max + 0.5 * rest = 2 + 1 = 3 (not 4).
    df = make_ohlcv(np.linspace(10, 110, 200))
    rules = [
        Rule(id="opt1", indicator="rsi", timeframe="D", kind="state", operator=">=",
             params={"length": 14}, rhs=50.0, required=False, weight=2.0, family="momentum"),
        Rule(id="opt2", indicator="rsi", timeframe="D", kind="state", operator=">=",
             params={"length": 14}, rhs=55.0, required=False, weight=2.0, family="momentum"),
    ]
    results = evaluate_rules(rules, {"D": df})
    assert all(r.passed for r in results)
    out = aggregate(rules, results)
    # earned = 2 + 0.5*2 = 3 ; possible = same = 3 -> 100
    assert out.score == pytest.approx(100.0)
    # Now add a third, non-passing optional in same family with weight 4 to swell `possible`.
    rules.append(Rule(id="opt3_unreachable", indicator="rsi", timeframe="D", kind="state",
                      operator=">=", params={"length": 14}, rhs=999.0,
                      required=False, weight=4.0, family="momentum"))
    results = evaluate_rules(rules, {"D": df})
    out = aggregate(rules, results)
    # possible = 4 + 0.5*(2+2) = 6 ; earned = 2 + 0.5*2 = 3 -> 50
    assert out.score == pytest.approx(50.0)


def test_or_group_passes_when_any_passes():
    df = make_ohlcv(np.linspace(10, 110, 200))
    rules = [
        Rule(id="or1", indicator="rsi", timeframe="D", kind="state", operator=">=",
             params={"length": 14}, rhs=50.0, required=True, group="g", group_mode="OR"),
        Rule(id="or2", indicator="rsi", timeframe="D", kind="state", operator=">=",
             params={"length": 14}, rhs=999.0, required=True, group="g", group_mode="OR"),
    ]
    results = evaluate_rules(rules, {"D": df})
    out = aggregate(rules, results)
    assert out.passed is True


# ---------------- presets ----------------

def test_apply_mode_strict_clamps_age():
    rules = [Rule(id="ev", indicator="macd", timeframe="D", kind="event",
                  operator="cross_above", params={"field": "macd"},
                  rhs={"indicator": "macd", "params": {}, "field": "signal"},
                  max_age_bars=10)]
    new_rules, min_score = apply_mode(rules, "strict")
    assert new_rules[0].max_age_bars == 1
    assert min_score == 60.0


def test_apply_mode_early_expands_age():
    rules = [Rule(id="ev", indicator="macd", timeframe="D", kind="event",
                  operator="cross_above", params={"field": "macd"},
                  rhs={"indicator": "macd", "params": {}, "field": "signal"},
                  max_age_bars=1)]
    new_rules, min_score = apply_mode(rules, "early")
    assert new_rules[0].max_age_bars == 3
    assert min_score == 0.0


def test_apply_mode_balanced_no_change():
    rules = [Rule(id="ev", indicator="macd", timeframe="D", kind="event",
                  operator="cross_above", params={"field": "macd"},
                  rhs={"indicator": "macd", "params": {}, "field": "signal"},
                  max_age_bars=2)]
    new_rules, min_score = apply_mode(rules, "balanced")
    assert new_rules[0].max_age_bars == 2
    assert min_score == 0.0
