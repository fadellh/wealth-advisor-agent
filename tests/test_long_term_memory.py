"""Unit tests for JsonLongTermMemory."""
import json
from datetime import datetime
from pathlib import Path

from wealth_advisor.memory.long_term import JsonLongTermMemory
from wealth_advisor.models import (
    AdvisoryReport, Anomaly, AnomalyDecision, Severity,
)


def _report(client_id="C001"):
    return AdvisoryReport(
        client_id=client_id,
        generated_at=datetime(2026, 5, 19, 10, 0, 0),
        executive_summary="Test summary.",
        top_concerns=["concern 1"],
        recommended_actions=["action 1"],
        overall_risk_level=Severity.MEDIUM,
        confidence_score=0.8,
        references_historical=False,
    )


def test_recall_returns_none_for_unknown_client(tmp_path: Path):
    ltm = JsonLongTermMemory(path=tmp_path / "ltm.json")
    assert ltm.recall("C999") is None


def test_save_then_recall_roundtrip(tmp_path: Path):
    ltm = JsonLongTermMemory(path=tmp_path / "ltm.json")
    anomaly = Anomaly(
        id="a1", transaction_id="t1", type="hybrid",
        detector="zscore", score=0.9, severity=Severity.HIGH,
        explanation="...", raw_signal={},
    )
    decision = AnomalyDecision(anomaly_id="a1", decision="keep", reviewer="auto")

    ltm.save("C001", _report(), [anomaly], [decision])
    history = ltm.recall("C001")

    assert history is not None
    assert history.past_anomaly_count == 1
    assert history.last_session_at is not None


def test_save_creates_file_if_missing(tmp_path: Path):
    path = tmp_path / "ltm.json"
    assert not path.exists()
    ltm = JsonLongTermMemory(path=path)
    ltm.save("C001", _report(), [], [])
    assert path.exists()


def test_save_appends_to_history(tmp_path: Path):
    ltm = JsonLongTermMemory(path=tmp_path / "ltm.json")
    ltm.save("C001", _report(), [], [])
    ltm.save("C001", _report(), [], [])

    data = json.loads((tmp_path / "ltm.json").read_text())
    assert len(data["C001"]["history"]) == 2


def test_history_capped_at_50_entries(tmp_path: Path):
    ltm = JsonLongTermMemory(path=tmp_path / "ltm.json")
    for _ in range(60):
        ltm.save("C001", _report(), [], [])

    data = json.loads((tmp_path / "ltm.json").read_text())
    assert len(data["C001"]["history"]) == 50
