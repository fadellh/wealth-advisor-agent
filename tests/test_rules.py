"""Unit tests for RulesEngine."""
from datetime import datetime

from wealth_advisor.models import Client, Transaction
from wealth_advisor.tools.rules import RulesEngine, default_rules


def _client(net_worth=850_000.0, risk="conservative"):
    return Client(
        id="C001", name="Test", age=62,
        risk_profile=risk, net_worth=net_worth, country="ID", occupation="retiree",
    )


def _txn(amount, hour=10, country="ID", merchant="Indomaret", category="groceries"):
    return Transaction(
        id=f"t-{amount}", client_id="C001",
        timestamp=datetime(2026, 4, 18, hour, 0),
        amount=amount, currency="USD",
        category=category, merchant=merchant, country=country,
    )


def _engine():
    eng = RulesEngine()
    for name, fn in default_rules():
        eng.register(name, fn)
    return eng


def test_rule_large_outflow_triggers_above_threshold():
    profile = _client(net_worth=100_000.0)
    hits = _engine().evaluate([_txn(amount=-30_000.0)], profile)
    assert any(h.rule == "large_outflow" for h in hits)


def test_rule_large_outflow_does_not_trigger_below_threshold():
    profile = _client(net_worth=100_000.0)
    hits = _engine().evaluate([_txn(amount=-5_000.0)], profile)
    assert not any(h.rule == "large_outflow" for h in hits)


def test_rule_off_hours_triggers():
    profile = _client()
    hits = _engine().evaluate([_txn(amount=-500.0, hour=3)], profile)
    assert any(h.rule == "off_hours" for h in hits)


def test_rule_cross_border_high_value_triggers():
    profile = _client()
    hits = _engine().evaluate(
        [_txn(amount=-25_000.0, country="SG", category="wire")], profile
    )
    assert any(h.rule == "cross_border_high_value" for h in hits)


def test_rule_repeated_new_merchant_triggers():
    profile = _client()
    txns = [
        _txn(amount=-1200.0, merchant="QuickPay LLC", category="transfer"),
        _txn(amount=-1300.0, merchant="QuickPay LLC", category="transfer"),
        _txn(amount=-1400.0, merchant="QuickPay LLC", category="transfer"),
    ]
    hits = _engine().evaluate(txns, profile)
    assert any(h.rule == "repeated_new_merchant" for h in hits)
