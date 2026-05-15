"""Rule evaluation engine.

Given:
  - rules: list[Rule]
  - tf_frames: dict[timeframe -> OHLCV DataFrame]

For each rule, compute the LHS series (the indicator the rule references),
the RHS series-or-scalar, then apply the operator.

State ops compare the latest bar.
Event ops detect close-confirmed crossovers within `max_age_bars` of the latest bar.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import indicators as ind
from .rules import Rule, RuleResult


# ------------------------------ indicator series cache ------------------------------

class IndicatorCache:
    """Per-symbol cache so two rules using the same indicator share one calc."""

    def __init__(self, tf_frames: dict[str, pd.DataFrame]):
        self.tf_frames = tf_frames
        self._cache: dict[tuple, Any] = {}

    def _key(self, tf: str, indicator: str, params_items: tuple) -> tuple:
        return (tf, indicator, params_items)

    def get(self, tf: str, indicator: str, params: dict):
        df = self.tf_frames.get(tf)
        if df is None or df.empty:
            return None
        key = self._key(tf, indicator, tuple(sorted(params.items())))
        if key in self._cache:
            return self._cache[key]

        close = df["Close"]
        if indicator == "rsi":
            out = ind.rsi(close, int(params.get("length", 14)))
        elif indicator == "ema":
            out = ind.ema(close, int(params["length"]))
        elif indicator == "macd":
            out = ind.macd(close, int(params.get("fast", 12)),
                           int(params.get("slow", 26)),
                           int(params.get("signal", 9)))
        elif indicator == "bb":
            out = ind.bollinger(close, int(params.get("length", 20)),
                                float(params.get("std", 2.0)))
        elif indicator == "price":
            out = close
        elif indicator == "liquidity":
            out = ind.avg_dollar_volume(df, int(params.get("length", 20)))
        else:
            out = None

        self._cache[key] = out
        return out


# ------------------------------ operator primitives ------------------------------

_STATE_OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">":  lambda a, b: a > b,
    "<":  lambda a, b: a < b,
    "==": lambda a, b: a == b,
}


def _to_series(x, index) -> pd.Series:
    if isinstance(x, pd.Series):
        return x
    if isinstance(x, pd.DataFrame):
        # caller should have selected a field; fall back to first column
        return x.iloc[:, 0]
    return pd.Series(x, index=index)


def _select_field(obj, field: str | None):
    if isinstance(obj, pd.DataFrame):
        if field is None:
            return obj.iloc[:, 0]
        if field in obj.columns:
            return obj[field]
        return None
    return obj


def _resolve_rhs(rule: Rule, cache: IndicatorCache, lhs_index):
    rhs = rule.rhs
    if isinstance(rhs, dict):
        series = cache.get(rule.timeframe, rhs["indicator"], rhs.get("params", {}))
        return _select_field(series, rhs.get("field"))
    return rhs


def _detect_event_age(lhs: pd.Series, rhs, op: str, max_age: int) -> int | None:
    """Return age_bars (0 = current bar) of the most recent crossover within window, else None."""
    n = max(int(max_age) + 1, 1)
    lhs_tail = lhs.tail(n + 1)  # need one extra for the shift
    if isinstance(rhs, pd.Series):
        rhs_tail = rhs.reindex(lhs_tail.index)
    else:
        rhs_tail = pd.Series(rhs, index=lhs_tail.index)

    if op == "cross_above":
        cond = (lhs_tail.shift(1) <= rhs_tail.shift(1)) & (lhs_tail > rhs_tail)
    elif op == "cross_below":
        cond = (lhs_tail.shift(1) >= rhs_tail.shift(1)) & (lhs_tail < rhs_tail)
    else:
        return None

    cond = cond.dropna()
    if cond.empty or not cond.any():
        return None
    # newest True wins; age in bars from the latest available bar
    last_idx = cond.index[-1]
    true_positions = np.where(cond.values)[0]
    last_true_pos = true_positions[-1]
    age = (len(cond) - 1) - last_true_pos
    return int(age) if age <= max_age else None


# ------------------------------ specialty: ema_chain ------------------------------

def _eval_ema_chain(rule: Rule, cache: IndicatorCache) -> RuleResult:
    lengths = list(rule.params.get("lengths", []))
    if len(lengths) < 2:
        return RuleResult(rule.id, False, reason="ema_chain needs >=2 lengths")
    op = rule.operator
    if op not in (">", "<"):
        return RuleResult(rule.id, False, reason="ema_chain only supports > or <")

    df = cache.tf_frames.get(rule.timeframe)
    if df is None or df.empty:
        return RuleResult(rule.id, False, reason="no data")

    series = [cache.get(rule.timeframe, "ema", {"length": L}) for L in lengths]
    if any(s is None or s.dropna().empty for s in series):
        return RuleResult(rule.id, False, reason="ema not ready")

    last_vals = [float(s.iloc[-1]) for s in series]
    cmp = (lambda a, b: a > b) if op == ">" else (lambda a, b: a < b)
    ok = all(cmp(last_vals[i], last_vals[i + 1]) for i in range(len(last_vals) - 1))
    return RuleResult(rule.id, ok, value=last_vals[0],
                      reason=" ".join(f"{L}:{v:.2f}" for L, v in zip(lengths, last_vals)))


# ------------------------------ main evaluator ------------------------------

def evaluate_rule(rule: Rule, cache: IndicatorCache) -> RuleResult:
    if rule.indicator == "ema_chain":
        return _eval_ema_chain(rule, cache)

    lhs_obj = cache.get(rule.timeframe, rule.indicator, rule.params)
    if lhs_obj is None:
        return RuleResult(rule.id, False, reason="no data")

    lhs = _select_field(lhs_obj, rule.params.get("field"))
    if lhs is None or (isinstance(lhs, pd.Series) and lhs.dropna().empty):
        return RuleResult(rule.id, False, reason="indicator empty")

    rhs = _resolve_rhs(rule, cache, lhs.index if isinstance(lhs, pd.Series) else None)

    # event ops
    if rule.kind == "event" or rule.operator in ("cross_above", "cross_below"):
        max_age = rule.max_age_bars if rule.max_age_bars is not None else 0
        age = _detect_event_age(lhs, rhs, rule.operator, max_age)
        passed = age is not None
        last_val = float(lhs.iloc[-1]) if pd.notna(lhs.iloc[-1]) else None
        return RuleResult(rule.id, passed, value=last_val, age_bars=age,
                          reason=f"{rule.operator} age={age}")

    # state ops
    op_fn = _STATE_OPS.get(rule.operator)
    if op_fn is None:
        return RuleResult(rule.id, False, reason=f"unsupported op {rule.operator}")

    last_lhs = lhs.iloc[-1]
    if isinstance(rhs, pd.Series):
        last_rhs = rhs.reindex(lhs.index).iloc[-1]
    else:
        last_rhs = rhs
    if pd.isna(last_lhs) or last_rhs is None or (isinstance(last_rhs, float) and pd.isna(last_rhs)):
        return RuleResult(rule.id, False, reason="nan")

    passed = bool(op_fn(last_lhs, last_rhs))
    return RuleResult(rule.id, passed, value=float(last_lhs),
                      reason=f"{last_lhs:.4f} {rule.operator} {last_rhs}")


def evaluate_rules(rules: list[Rule], tf_frames: dict[str, pd.DataFrame]) -> list[RuleResult]:
    cache = IndicatorCache(tf_frames)
    return [evaluate_rule(r, cache) for r in rules]
