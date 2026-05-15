"""Mode presets: early / balanced / strict.

A preset returns a transform applied to the user's rule list, plus a minimum
score threshold to qualify as "passed" in addition to the required gate.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .rules import Rule


@dataclass(frozen=True)
class Mode:
    name: str
    min_score: float
    age_clamp: int | None  # if set, max_age_bars is min(existing or large, age_clamp)
    age_expand: int        # add to existing max_age_bars (after clamp)


MODES = {
    "early":    Mode("early",    min_score=0.0,  age_clamp=None, age_expand=2),
    "balanced": Mode("balanced", min_score=0.0,  age_clamp=None, age_expand=0),
    "strict":   Mode("strict",   min_score=60.0, age_clamp=1,    age_expand=0),
}


def apply_mode(rules: list[Rule], mode_name: str) -> tuple[list[Rule], float]:
    mode = MODES.get(mode_name, MODES["balanced"])
    new_rules: list[Rule] = []
    for r in rules:
        if r.kind == "event":
            base = r.max_age_bars if r.max_age_bars is not None else 0
            if mode.age_clamp is not None:
                base = min(base, mode.age_clamp)
            base = base + mode.age_expand
            new_rules.append(replace(r, max_age_bars=base))
        else:
            new_rules.append(r)
    return new_rules, mode.min_score
