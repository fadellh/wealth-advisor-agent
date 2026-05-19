"""AnalyzerAgent -- combines statistical, rule-based, and LLM-explained anomalies."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime

from wealth_advisor.errors import LLMError
from wealth_advisor.models import Anomaly, SessionContext, Severity, TraceEvent

log = logging.getLogger(__name__)

# Cap LLM calls per session (cost guard)
MAX_LLM_EXPLAIN = 5


class AnalyzerAgent:
    name = "analyzer"

    def __init__(self, stats, rules_engine, llm=None) -> None:
        self.stats = stats
        self.rules = rules_engine
        self.llm = llm  # may be None; falls back to template

    # --- Pure detection ----------------------------------------

    def _detect(self, ctx: SessionContext) -> list[Anomaly]:
        txns = ctx.transactions
        profile = ctx.client_profile
        assert profile is not None  # data_fetcher guarantees this

        z_hits = self.stats.zscore_outliers(txns, field="amount", threshold=2.0)
        iqr_hits = self.stats.iqr_outliers_per_category(txns)
        rule_hits = self.rules.evaluate(txns, profile)

        anomalies: dict[str, Anomaly] = {}

        for z in z_hits:
            a_id = str(uuid.uuid4())[:8]
            anomalies[z["transaction_id"]] = Anomaly(
                id=a_id, transaction_id=z["transaction_id"],
                type="statistical", detector="zscore_amount",
                score=min(abs(z["zscore"]) / 5.0, 1.0),
                severity=Severity.HIGH if abs(z["zscore"]) > 3 else Severity.MEDIUM,
                explanation="", raw_signal=z,
            )

        for i in iqr_hits:
            tid = i["transaction_id"]
            if tid in anomalies:
                anomalies[tid].type = "hybrid"
                anomalies[tid].detector += " + iqr_per_category"
                anomalies[tid].raw_signal.update({"iqr": i})
            else:
                a_id = str(uuid.uuid4())[:8]
                anomalies[tid] = Anomaly(
                    id=a_id, transaction_id=tid,
                    type="statistical", detector="iqr_per_category",
                    score=0.5, severity=Severity.MEDIUM,
                    explanation="", raw_signal=i,
                )

        for hit in rule_hits:
            tid = hit.transaction_id
            if tid in anomalies:
                anomalies[tid].type = "hybrid"
                anomalies[tid].detector += f" + rule:{hit.rule}"
                anomalies[tid].severity = max(
                    anomalies[tid].severity, hit.severity, key=_sev_rank
                )
                anomalies[tid].raw_signal.update({hit.rule: hit.detail})
            else:
                a_id = str(uuid.uuid4())[:8]
                anomalies[tid] = Anomaly(
                    id=a_id, transaction_id=tid,
                    type="rule", detector=f"rule:{hit.rule}",
                    score=_sev_score(hit.severity),
                    severity=hit.severity,
                    explanation="", raw_signal={hit.rule: hit.detail},
                )

        return sorted(
            anomalies.values(),
            key=lambda a: (_sev_rank(a.severity), a.score),
            reverse=True,
        )

    # --- Explanation (LLM or template) -------------------------

    def _explain(self, anomaly: Anomaly, profile) -> str:
        if self.llm is None:
            return self._template_explanation(anomaly, profile)
        try:
            return self.llm.explain(anomaly, profile)
        except LLMError as e:
            log.warning("llm.explain_failed", extra={"error": str(e), "anomaly_id": anomaly.id})
            return self._template_explanation(anomaly, profile)

    @staticmethod
    def _template_explanation(anomaly: Anomaly, profile) -> str:
        return (
            f"Anomaly detected by {anomaly.detector}. "
            f"Severity: {anomaly.severity.value}. "
            f"Score: {anomaly.score:.2f}. "
            f"Client {profile.name} risk profile is {profile.risk_profile}; "
            f"this transaction warrants review."
        )

    # --- Public ------------------------------------------------

    def run(self, ctx: SessionContext) -> SessionContext:
        t0 = time.perf_counter()
        ctx.trace.append(TraceEvent(
            timestamp=datetime.now(), agent=self.name, event="agent.analyzer.start"
        ))

        anomalies = self._detect(ctx)
        for a in anomalies[:MAX_LLM_EXPLAIN]:
            a.explanation = self._explain(a, ctx.client_profile)
        for a in anomalies[MAX_LLM_EXPLAIN:]:
            a.explanation = self._template_explanation(a, ctx.client_profile)

        ctx.anomalies = anomalies
        log.info("analyzer.complete", extra={
            "session_id": ctx.session_id, "anomaly_count": len(anomalies),
        })
        ctx.trace.append(TraceEvent(
            timestamp=datetime.now(),
            agent=self.name,
            event="agent.analyzer.complete",
            duration_ms=(time.perf_counter() - t0) * 1000,
            payload={"anomaly_count": len(anomalies)},
        ))
        return ctx


# helpers
_SEV_ORDER = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}


def _sev_rank(s: Severity) -> int:
    return _SEV_ORDER[s]


def _sev_score(s: Severity) -> float:
    return {Severity.LOW: 0.3, Severity.MEDIUM: 0.6, Severity.HIGH: 0.9}[s]
