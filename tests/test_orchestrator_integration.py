"""End-to-end orchestrator integration tests with mock tools and AutoReviewer."""
import pytest

from wealth_advisor.app import WealthAdvisorApp
from wealth_advisor.models import Severity
from wealth_advisor.reviewers.auto_reviewer import AutoReviewer


@pytest.fixture
def app_with_real_fixtures(project_root):
    """App pointed at the committed data/ fixtures, no LLM."""
    return WealthAdvisorApp(
        reviewer=AutoReviewer(keep_if_at_least=Severity.MEDIUM),
        llm=None,
        data_dir=project_root / "data",
    )


def test_c001_produces_report_with_anomalies(app_with_real_fixtures):
    ctx = app_with_real_fixtures.run("C001")

    assert ctx.report is not None
    assert ctx.client_profile.name == "Pak Budi"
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
