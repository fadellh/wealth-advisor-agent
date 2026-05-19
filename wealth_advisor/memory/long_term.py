"""JSON-backed long-term memory with atomic writes."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from wealth_advisor.models import (
    AdvisoryReport, Anomaly, AnomalyDecision, HistoricalSummary, Severity,
)

log = logging.getLogger(__name__)

HISTORY_CAP = 50


class JsonLongTermMemory:
    """Long-term memory persisted to a JSON file."""

    name = "ltm_json"

    def __init__(self, path: Path = Path("data/long_term_memory.json")) -> None:
        self.path = Path(path)

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text())
        except json.JSONDecodeError:
            log.warning("ltm file corrupt, returning empty", extra={"path": str(self.path)})
            return {}

    def _atomic_write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        tmp.replace(self.path)

    def recall(self, client_id: str, k: int = 5) -> HistoricalSummary | None:
        data = self._read()
        entry = data.get(client_id)
        if not entry or not entry.get("history"):
            return None
        recent = entry["history"][-k:]
        return HistoricalSummary(
            last_session_at=datetime.fromisoformat(recent[-1]["timestamp"]),
            past_anomaly_count=sum(h["anomaly_count"] for h in recent),
            past_risk_trend=[Severity(h["risk_level"]) for h in recent],
            summary_text=" | ".join(h["summary"][:120] for h in recent),
        )

    def save(
        self,
        client_id: str,
        report: AdvisoryReport,
        anomalies: list[Anomaly],
        decisions: list[AnomalyDecision],
    ) -> None:
        data = self._read()
        entry = data.setdefault(client_id, {"client_name": "", "history": []})
        kept = sum(1 for d in decisions if d.decision == "keep")
        compact = {
            "timestamp": datetime.now().isoformat(),
            "session_id": f"s-{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}",
            "anomaly_count": len(anomalies),
            "kept_count": kept,
            "risk_level": report.overall_risk_level.value,
            "summary": report.executive_summary[:300],
            "top_concerns": report.top_concerns[:3],
        }
        entry["history"].append(compact)
        # Cap the in-memory history. We log explicitly when this fires so the
        # truncation is auditable -- silent dropping of audit-trail rows is
        # exactly the failure mode SEC 17a-4 / FINRA 4511 are designed to
        # catch. Production storage (Postgres / WORM append-only) would not
        # truncate; this cap is a demo-scope safety against the JSON file
        # growing unbounded.
        if len(entry["history"]) > HISTORY_CAP:
            dropped = len(entry["history"]) - HISTORY_CAP
            log.warning(
                "ltm.history_capped",
                extra={
                    "client_id": client_id,
                    "dropped_entries": dropped,
                    "cap": HISTORY_CAP,
                },
            )
            entry["history"] = entry["history"][-HISTORY_CAP:]
        self._atomic_write(data)
