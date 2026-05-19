"""AutoReviewer -- non-interactive HITL implementation. Used in tests and CI."""
from __future__ import annotations

from wealth_advisor.models import Anomaly, AnomalyDecision, SessionContext, Severity


_RANK = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}


class AutoReviewer:
    name = "auto"

    def __init__(self, keep_if_at_least: Severity = Severity.MEDIUM) -> None:
        self.threshold = keep_if_at_least

    def review_anomalies(
        self,
        anomalies: list[Anomaly],
        ctx: SessionContext,
    ) -> list[AnomalyDecision]:
        threshold = _RANK[self.threshold]
        return [
            AnomalyDecision(
                anomaly_id=a.id,
                decision="keep" if _RANK[a.severity] >= threshold else "dismiss",
                reviewer="auto",
                note=f"threshold>={self.threshold.value}",
            )
            for a in anomalies
        ]
