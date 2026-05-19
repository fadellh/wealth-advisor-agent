"""Unit tests for StatsTool."""
from datetime import datetime

from wealth_advisor.models import Transaction
from wealth_advisor.tools.stats import StatsTool


def _txn(id_, amount, category="groceries"):
    return Transaction(
        id=id_,
        client_id="C001",
        timestamp=datetime(2026, 4, 1),
        amount=amount,
        currency="USD",
        category=category,
        merchant="Test",
        country="ID",
    )


def test_zscore_outliers_finds_extreme_values():
    txns = [_txn(f"t{i}", -50.0) for i in range(10)]
    txns.append(_txn("t-big", -25000.0))

    stats = StatsTool()
    outliers = stats.zscore_outliers(txns, field="amount", threshold=2.0)

    assert len(outliers) == 1
    assert outliers[0]["transaction_id"] == "t-big"
    assert outliers[0]["zscore"] < -2.0


def test_zscore_returns_empty_for_homogeneous_data():
    txns = [_txn(f"t{i}", -100.0) for i in range(10)]
    stats = StatsTool()
    assert stats.zscore_outliers(txns, field="amount", threshold=2.0) == []


def test_zscore_handles_empty_list():
    stats = StatsTool()
    assert stats.zscore_outliers([], field="amount") == []


def test_iqr_outliers_per_category_isolates_by_category():
    rest_txns = [_txn(f"r{i}", -80.0, "restaurant") for i in range(8)]
    rest_txns.append(_txn("r-big", -650.0, "restaurant"))
    grc_txns = [_txn(f"g{i}", -50.0, "groceries") for i in range(8)]

    stats = StatsTool()
    outliers = stats.iqr_outliers_per_category(rest_txns + grc_txns)

    transaction_ids = {o["transaction_id"] for o in outliers}
    assert "r-big" in transaction_ids
    assert not any(o["transaction_id"].startswith("g") for o in outliers)
