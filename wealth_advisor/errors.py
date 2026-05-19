"""Exception hierarchy. Severity is encoded in the class tree."""
from __future__ import annotations


class WealthAdvisorError(Exception):
    """Base class for all errors in this system."""


# --- Recoverable: caller can degrade gracefully -------------------

class ToolUnavailableError(WealthAdvisorError):
    """An external tool failed. Fallback should be attempted."""


class LLMError(ToolUnavailableError):
    """LLM provider failed. Fallback to template/mock."""


class MarketDataUnavailable(ToolUnavailableError):
    """Market data unavailable. Analyzer proceeds without market context."""


# --- Non-recoverable: session must abort --------------------------

class DataUnavailableError(WealthAdvisorError):
    """Critical client data missing. Cannot proceed."""


class ClientNotFoundError(DataUnavailableError):
    """Client ID does not exist in CRM."""


# --- Validation: input was wrong ----------------------------------

class InvalidInputError(WealthAdvisorError):
    """Input does not match expected shape."""


# --- Control flow (not really an error) ---------------------------

class HITLPendingException(WealthAdvisorError):
    """Streamlit pause-resume signal. Not an error -- control flow."""

    def __init__(self, anomalies):
        super().__init__("HITL review pending")
        self.anomalies = anomalies
