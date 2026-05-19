"""Rule-based anomaly detection. Rules are pluggable functions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from wealth_advisor.models import Client, Severity, Transaction


@dataclass
class RuleHit:
    rule: str
    transaction_id: str
    severity: Severity
    detail: dict


# A rule is a callable: (transactions, profile) -> list[RuleHit]
RuleFn = Callable[[list[Transaction], Client], list[RuleHit]]


class RulesEngine:
    """Registry of named rule functions."""

    name = "rules"

    def __init__(self) -> None:
        self._rules: list[tuple[str, RuleFn]] = []

    def register(self, name: str, fn: RuleFn) -> None:
        self._rules.append((name, fn))

    def evaluate(self, txns: list[Transaction], profile: Client) -> list[RuleHit]:
        hits: list[RuleHit] = []
        for _name, fn in self._rules:
            try:
                hits.extend(fn(txns, profile))
            except Exception:
                # A single broken rule should not break the engine.
                continue
        return hits


# --- Built-in rules ----------------------------------------------

def rule_large_outflow(txns: list[Transaction], profile: Client) -> list[RuleHit]:
    """Single outflow > 10% of net worth."""
    threshold = 0.10 * profile.net_worth
    return [
        RuleHit(
            rule="large_outflow",
            transaction_id=t.id,
            severity=Severity.HIGH if abs(t.amount) > 0.20 * profile.net_worth else Severity.MEDIUM,
            detail={"amount": t.amount, "pct_net_worth": abs(t.amount) / profile.net_worth},
        )
        for t in txns
        if t.amount < 0 and abs(t.amount) > threshold
    ]


def rule_off_hours(txns: list[Transaction], profile: Client) -> list[RuleHit]:
    """Transaction between 1AM and 5AM local time."""
    return [
        RuleHit(
            rule="off_hours",
            transaction_id=t.id,
            severity=Severity.LOW,
            detail={"hour": t.timestamp.hour},
        )
        for t in txns
        if 1 <= t.timestamp.hour <= 5
    ]


def rule_cross_border_high_value(txns: list[Transaction], profile: Client) -> list[RuleHit]:
    """Cross-border transaction > $10,000."""
    return [
        RuleHit(
            rule="cross_border_high_value",
            transaction_id=t.id,
            severity=Severity.HIGH,
            detail={"country": t.country, "home": profile.country, "amount": t.amount},
        )
        for t in txns
        if t.country != profile.country and abs(t.amount) > 10_000
    ]


def rule_repeated_new_merchant(txns: list[Transaction], profile: Client) -> list[RuleHit]:
    """Same merchant appears 3+ times in this batch (unfamiliar pattern)."""
    counts = Counter(t.merchant for t in txns)
    repeated = {m for m, c in counts.items() if c >= 3}
    return [
        RuleHit(
            rule="repeated_new_merchant",
            transaction_id=t.id,
            severity=Severity.MEDIUM,
            detail={"merchant": t.merchant, "occurrences": counts[t.merchant]},
        )
        for t in txns
        if t.merchant in repeated
    ]


def default_rules() -> list[tuple[str, RuleFn]]:
    return [
        ("large_outflow", rule_large_outflow),
        ("off_hours", rule_off_hours),
        ("cross_border_high_value", rule_cross_border_high_value),
        ("repeated_new_merchant", rule_repeated_new_merchant),
    ]
