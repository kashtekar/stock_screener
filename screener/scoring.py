"""Combine RuleResults into pass/fail + ranking score.

Required rules form an AND gate (within their group; groups combine per group_mode).
Optional rules contribute weighted score, with redundancy capped by `family`:
  - within a family, the strongest passing rule contributes full weight,
    additional ones contribute weight * 0.5.
Final score is normalized to 0..100 against the maximum possible weighted sum.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .rules import Rule, RuleResult


@dataclass
class ScoreOutcome:
    passed: bool
    score: float
    required_passed: int
    required_total: int
    optional_passed: int
    optional_total: int
    detail: dict


def _group_pass(rules: list[Rule], results: dict[str, RuleResult]) -> bool:
    by_group: dict[str, list[Rule]] = defaultdict(list)
    for r in rules:
        if r.required:
            by_group[r.group].append(r)
    if not by_group:
        return True
    for group, grp_rules in by_group.items():
        mode = grp_rules[0].group_mode
        oks = [results[r.id].passed for r in grp_rules]
        if mode == "OR":
            if not any(oks):
                return False
        else:  # AND
            if not all(oks):
                return False
    return True


def aggregate(rules: list[Rule], results: list[RuleResult]) -> ScoreOutcome:
    by_id = {res.rule_id: res for res in results}

    required_rules = [r for r in rules if r.required]
    optional_rules = [r for r in rules if not r.required]

    required_passed_count = sum(1 for r in required_rules if by_id[r.id].passed)
    optional_passed_count = sum(1 for r in optional_rules if by_id[r.id].passed)

    gate = _group_pass(rules, by_id)

    # Weighted optional score with family redundancy cap.
    fam_passed_weights: dict[str, list[float]] = defaultdict(list)
    fam_total_weights: dict[str, list[float]] = defaultdict(list)
    for r in optional_rules:
        fam_total_weights[r.family].append(r.weight)
        if by_id[r.id].passed:
            fam_passed_weights[r.family].append(r.weight)

    def family_contribution(weights: list[float]) -> float:
        if not weights:
            return 0.0
        sw = sorted(weights, reverse=True)
        return sw[0] + 0.5 * sum(sw[1:])

    earned = sum(family_contribution(w) for w in fam_passed_weights.values())
    possible = sum(family_contribution(w) for w in fam_total_weights.values())
    score = round((earned / possible) * 100.0, 2) if possible > 0 else (100.0 if gate else 0.0)

    return ScoreOutcome(
        passed=gate,
        score=score,
        required_passed=required_passed_count,
        required_total=len(required_rules),
        optional_passed=optional_passed_count,
        optional_total=len(optional_rules),
        detail={r.id: by_id[r.id] for r in rules},
    )
