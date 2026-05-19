"""CLIReviewer -- terminal-based HITL."""
from __future__ import annotations

from wealth_advisor.models import Anomaly, AnomalyDecision, SessionContext


class CLIReviewer:
    name = "cli"

    def review_anomalies(
        self,
        anomalies: list[Anomaly],
        ctx: SessionContext,
    ) -> list[AnomalyDecision]:
        print(f"\n=== HITL Checkpoint -- {len(anomalies)} anomaly to review ===\n")
        decisions: list[AnomalyDecision] = []
        for i, a in enumerate(anomalies, 1):
            print(f"[{i}/{len(anomalies)}] severity={a.severity.value} score={a.score:.2f}")
            print(f"     detector: {a.detector}")
            print(f"     explanation: {a.explanation}")
            choice = input("     [k]eep / [d]ismiss / [s]kip-rest-as-keep: ").strip().lower()
            if choice == "s":
                decisions.append(AnomalyDecision(
                    anomaly_id=a.id, decision="keep", reviewer=self.name,
                ))
                for rest in anomalies[i:]:
                    decisions.append(AnomalyDecision(
                        anomaly_id=rest.id, decision="keep", reviewer="auto-skip",
                    ))
                break
            decision = "dismiss" if choice == "d" else "keep"
            decisions.append(AnomalyDecision(
                anomaly_id=a.id, decision=decision, reviewer=self.name,
            ))
        return decisions
