"""End-to-end orchestrator integration tests with mock tools and AutoReviewer."""
import shutil

import pytest

from wealth_advisor.app import WealthAdvisorApp
from wealth_advisor.models import Severity
from wealth_advisor.reviewers.auto_reviewer import AutoReviewer


@pytest.fixture
def app_with_real_fixtures(project_root, tmp_path):
    """App pointed at a TMP copy of the committed data/ fixtures.

    We copy fixtures so the orchestrator's ltm.save() does not pollute the
    checked-in `data/long_term_memory.json`.
    """
    for name in ("clients.json", "transactions.json", "market_context.json", "long_term_memory.json"):
        shutil.copy(project_root / "data" / name, tmp_path / name)
    return WealthAdvisorApp(
        reviewer=AutoReviewer(keep_if_at_least=Severity.MEDIUM),
        llm=None,
        data_dir=tmp_path,
    )


def test_c001_produces_report_with_anomalies(app_with_real_fixtures):
    ctx = app_with_real_fixtures.run("C001")

    assert ctx.report is not None
    assert ctx.client_profile.name == "Alex Chen"
    assert len(ctx.anomalies) >= 1
    assert ctx.report.overall_risk_level in {Severity.MEDIUM, Severity.HIGH}
    assert ctx.report.confidence_score > 0


def test_c002_minimal_or_no_anomalies(app_with_real_fixtures):
    ctx = app_with_real_fixtures.run("C002")

    # Either HITL skipped (no anomalies) or only LOW severity (auto-dismissed)
    assert ctx.report is not None
    events = [t.event for t in ctx.trace]
    assert "session.end" in events


def test_c003_uses_historical_memory(app_with_real_fixtures):
    ctx = app_with_real_fixtures.run("C003")
    assert ctx.historical_summary is not None
    assert ctx.report.references_historical is True


def test_trace_starts_and_ends(app_with_real_fixtures):
    ctx = app_with_real_fixtures.run("C001")
    events = [t.event for t in ctx.trace]
    assert "session.start" in events
    assert "session.end" in events
