"""WealthAdvisorApp -- composition root. Wires all dependencies."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from wealth_advisor.agents.analyzer import AnalyzerAgent
from wealth_advisor.agents.data_fetcher import DataFetcherAgent
from wealth_advisor.agents.insight import InsightAgent
from wealth_advisor.agents.orchestrator import OrchestratorAgent
from wealth_advisor.memory.long_term import JsonLongTermMemory
from wealth_advisor.models import SessionContext, Severity
from wealth_advisor.reviewers.auto_reviewer import AutoReviewer
from wealth_advisor.tools.crm import JsonCRMTool
from wealth_advisor.tools.market import JsonMarketTool
from wealth_advisor.tools.rules import RulesEngine, default_rules
from wealth_advisor.tools.stats import StatsTool


class WealthAdvisorApp:
    """One entry point. Inject implementations to swap behavior."""

    def __init__(
        self,
        crm=None,
        market=None,
        ltm=None,
        reviewer=None,
        llm=None,
        data_dir: Path = Path("data"),
    ) -> None:
        data_dir = Path(data_dir)
        self.crm = crm or JsonCRMTool(
            clients_file=data_dir / "clients.json",
            transactions_file=data_dir / "transactions.json",
        )
        self.market = market or JsonMarketTool(market_file=data_dir / "market_context.json")
        self.ltm = ltm or JsonLongTermMemory(path=data_dir / "long_term_memory.json")
        self.reviewer = reviewer or AutoReviewer(keep_if_at_least=Severity.MEDIUM)

        rules_engine = RulesEngine()
        for name, fn in default_rules():
            rules_engine.register(name, fn)

        self.orchestrator = OrchestratorAgent(
            fetcher=DataFetcherAgent(self.crm, self.market, self.ltm),
            analyzer=AnalyzerAgent(StatsTool(), rules_engine, llm=llm),
            insight=InsightAgent(llm=llm),
            reviewer=self.reviewer,
            ltm=self.ltm,
        )

    def run(self, client_id: str) -> SessionContext:
        ctx = SessionContext(
            session_id=f"s-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            client_id=client_id,
            started_at=datetime.now(),
        )
        return self.orchestrator.run(ctx)
