"""End-to-end error path verification."""
import shutil
from pathlib import Path

import pytest

from wealth_advisor.app import WealthAdvisorApp
from wealth_advisor.errors import ClientNotFoundError, LLMError
from wealth_advisor.models import Severity
from wealth_advisor.reviewers.auto_reviewer import AutoReviewer
from wealth_advisor.tools.llm import LLMTool, MockProvider


class FailingLLM:
    """A provider that always raises."""
    name = "failing"

    def complete(self, prompt: str, **kwargs) -> str:
        raise LLMError("simulated provider failure")


def _copy_fixtures(src: Path, dst: Path, names) -> None:
    for n in names:
        shutil.copy(src / n, dst / n)


def test_unknown_client_raises(project_root, tmp_path):
    _copy_fixtures(
        project_root / "data", tmp_path,
        ["clients.json", "transactions.json", "market_context.json", "long_term_memory.json"],
    )
    app = WealthAdvisorApp(reviewer=AutoReviewer(), data_dir=tmp_path)
    with pytest.raises(ClientNotFoundError):
        app.run("C999")


def test_llm_failure_falls_back_to_template(project_root, tmp_path):
    """When LLM explain/synthesize fails, the system must still produce a report."""
    _copy_fixtures(
        project_root / "data", tmp_path,
        ["clients.json", "transactions.json", "market_context.json", "long_term_memory.json"],
    )
    llm = LLMTool(provider=FailingLLM())
    app = WealthAdvisorApp(
        reviewer=AutoReviewer(keep_if_at_least=Severity.MEDIUM),
        llm=llm,
        data_dir=tmp_path,
    )
    ctx = app.run("C001")

    # System recovered
    assert ctx.report is not None
    # Degradation surfaced
    assert "llm_synthesize_failed" in ctx.warnings or ctx.report.confidence_score <= 0.5


def test_missing_market_file_still_produces_report(project_root, tmp_path):
    """Copy fixtures without market_context.json; report still generated."""
    # only clients and transactions exist
    _copy_fixtures(
        project_root / "data", tmp_path,
        ["clients.json", "transactions.json"],
    )
    app = WealthAdvisorApp(
        reviewer=AutoReviewer(),
        llm=LLMTool(provider=MockProvider()),
        data_dir=tmp_path,
    )
    ctx = app.run("C001")

    assert ctx.report is not None
    assert "market_data_unavailable" in ctx.warnings
