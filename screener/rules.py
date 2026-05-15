"""Rule schema and helpers. Indicator-agnostic — engine.py interprets these."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

Timeframe = Literal["4h", "D", "W", "M", "Q"]
Kind      = Literal["state", "event"]
Operator  = Literal[">=", "<=", ">", "<", "==", "cross_above", "cross_below"]
GroupMode = Literal["AND", "OR"]


@dataclass(frozen=True)
class Rule:
    id: str
    indicator: str                # "rsi" | "ema" | "ema_chain" | "macd" | "bb" | "price" | "liquidity"
    timeframe: Timeframe
    kind: Kind
    operator: Operator
    params: dict = field(default_factory=dict)
    rhs: Any = None               # constant, or {"indicator": "...", "params": {...}, "field": "..."}
    required: bool = True
    weight: float = 1.0
    family: str = "generic"       # redundancy bucket
    max_age_bars: Optional[int] = None  # only meaningful for events
    group: str = "default"
    group_mode: GroupMode = "AND"
    label: str = ""               # human-readable description for the UI


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    passed: bool
    value: Optional[float] = None
    age_bars: Optional[int] = None
    reason: str = ""


def collect_timeframes(rules: list[Rule]) -> set[str]:
    return {r.timeframe for r in rules}
