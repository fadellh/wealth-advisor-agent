"""StreamlitReviewer -- HITL backed by st.session_state. Raises HITLPending until ready."""
from __future__ import annotations

from wealth_advisor.errors import HITLPendingException
from wealth_advisor.models import Anomaly, AnomalyDecision, SessionContext


class StreamlitReviewer:
    """
    Backed by a dict that the Streamlit UI fills in.

    Workflow:
      1. App.run() invokes the orchestrator.
      2. Orchestrator calls review_anomalies(...).
      3. If decisions for all anomalies are NOT yet in `holder`, we raise
         HITLPendingException with the anomalies. Streamlit catches it,
         renders the form, populates `holder`, and reruns.
      4. On re-run, all decisions are present, and we return them.
    """
    name = "streamlit"

    def __init__(self, holder: dict[str, str]) -> None:
        # holder maps anomaly_id -> "keep" | "dismiss"
        self.holder = holder

    def review_anomalies(
        self,
        anomalies: list[Anomaly],
        ctx: SessionContext,
    ) -> list[AnomalyDecision]:
        missing = [a for a in anomalies if a.id not in self.holder]
        if missing:
            raise HITLPendingException(anomalies, ctx=ctx)
        return [
            AnomalyDecision(
                anomaly_id=a.id,
                decision=self.holder[a.id],  # type: ignore[arg-type]
                reviewer=self.name,
            )
            for a in anomalies
        ]
