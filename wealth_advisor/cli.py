"""CLI runner: python -m wealth_advisor run --client C001"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from wealth_advisor.app import WealthAdvisorApp


def _ms(ts: datetime, base: datetime) -> str:
    return f"+{int((ts - base).total_seconds() * 1000)}ms"


def _serialize(ctx, llm_provider_name: str | None = None) -> dict:
    """Compact, reviewer-friendly final JSON."""
    return {
        "session_id": ctx.session_id,
        "client_id": ctx.client_id,
        "client_name": ctx.client_profile.name if ctx.client_profile else None,
        "generated_at": ctx.report.generated_at.isoformat() if ctx.report else None,
        "report": ctx.report.model_dump(mode="json") if ctx.report else None,
        "anomalies": [
            {
                **a.model_dump(mode="json"),
                "decision": next(
                    (d.decision for d in ctx.hitl_decisions if d.anomaly_id == a.id),
                    "auto-kept",
                ),
            }
            for a in ctx.anomalies
        ],
        "metadata": {
            "agents_executed": sorted({t.agent for t in ctx.trace}),
            "llm_provider_used": llm_provider_name,
            "warnings": ctx.warnings,
            "hitl_triggered": any(t.event == "hitl.checkpoint.start" for t in ctx.trace),
            "trace_summary": [
                {"t": _ms(t.timestamp, ctx.started_at), "agent": t.agent, "event": t.event}
                for t in ctx.trace
            ],
        },
    }


def main() -> None:
    from wealth_advisor.logging_config import setup_logging
    setup_logging(level="INFO")

    # Lightweight .env loader so the CLI also picks up API keys without
    # depending on shell export. No-op if .env is missing.
    import os
    _env_path = Path(".env")
    if _env_path.exists():
        for _line in _env_path.read_text().splitlines():
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _, _v = _line.partition("=")
            _k = _k.strip()
            _v = _v.strip().strip('"').strip("'")
            if _k and _k not in os.environ:
                os.environ[_k] = _v

    parser = argparse.ArgumentParser(prog="wealth-advisor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run an analysis session for one client")
    run.add_argument("--client", required=True, help="Client ID, e.g. C001")
    run.add_argument("--reviewer", default="auto", choices=["auto", "cli"])
    run.add_argument("--data-dir", default="data")

    args = parser.parse_args()
    if args.cmd != "run":
        parser.print_help()
        sys.exit(1)

    if args.reviewer == "cli":
        from wealth_advisor.reviewers.cli_reviewer import CLIReviewer
        reviewer = CLIReviewer()
    else:
        reviewer = None  # AutoReviewer default

    from wealth_advisor.tools.llm import LLMTool, get_default_provider
    llm = LLMTool(provider=get_default_provider())

    app = WealthAdvisorApp(
        reviewer=reviewer,
        llm=llm,
        data_dir=Path(args.data_dir),
    )

    from wealth_advisor.errors import WealthAdvisorError
    try:
        ctx = app.run(args.client)
    except WealthAdvisorError as e:
        print(f"\nError ({type(e).__name__}): {e}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(_serialize(ctx, llm_provider_name=llm.provider_name), indent=2, default=str))
