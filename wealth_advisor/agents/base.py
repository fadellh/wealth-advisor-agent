"""Agent protocol. Every agent implements run(ctx) -> ctx."""
from __future__ import annotations

from typing import Protocol

from wealth_advisor.models import SessionContext


class Agent(Protocol):
    name: str

    def run(self, ctx: SessionContext) -> SessionContext: ...
