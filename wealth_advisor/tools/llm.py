"""LLM tool stub -- replaced with full provider abstraction in Phase 4."""
from __future__ import annotations


class MockProvider:
    name = "mock"

    def complete(self, prompt: str, **kwargs) -> str:
        return f"[mock] {prompt[:80]}..."


class LLMTool:
    name = "llm"

    def __init__(self, provider) -> None:
        self.provider = provider

    @property
    def provider_name(self) -> str:
        return self.provider.name

    def explain(self, anomaly, profile) -> str:
        return self.provider.complete(
            f"Explain anomaly {anomaly.id} for {profile.name}"
        )

    def synthesize(self, ctx):
        # Stub: returning None tells InsightAgent to use its template path.
        return None


def get_default_provider():
    return MockProvider()
