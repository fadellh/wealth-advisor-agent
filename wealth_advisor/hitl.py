"""HumanReviewer protocol -- three implementations: Auto, CLI, Streamlit."""
from __future__ import annotations

from typing import Protocol

from wealth_advisor.models import Anomaly, AnomalyDecision, SessionContext


class HumanReviewer(Protocol):
    name: str

    def review_anomalies(
        self,
        anomalies: list[Anomaly],
        ctx: SessionContext,
    ) -> list[AnomalyDecision]: ...
