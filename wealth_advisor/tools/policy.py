"""FirmPolicyTool -- a stub Knowledge Agent style policy/regulation lookup.

In a real compliance-first AI system (cf. Glynac's Knowledge Agent), this tool
would back onto a vector store of the firm's internal policy documents plus
regulatory sources (SEC, FINRA rule corpus). The compliance-investigating
agent would call it whenever it needed to ground a decision in a specific
firm rule or regulatory requirement.

For the take-home, the implementation is a curated mock with a handful of
plausible policy snippets. The agent's ability to *call* the tool, the
returned shape, and the audit lineage (the tool call appears in the trace)
are what matters here.
"""
from __future__ import annotations


# Curated policy snippets. In production this is RAG over firm policy + SEC
# rules. Keys are normalized topics; values are the snippet the policy bot
# returns to the agent.
_POLICY_SNIPPETS: dict[str, str] = {
    "cross_border_wire": (
        "Firm Policy 4.2 (Cross-Border Wires): Any outbound wire of >$10,000 "
        "to a non-US beneficiary requires (a) enhanced KYC verification on "
        "the receiving party, (b) source-of-funds documentation, and (c) "
        "supervisor sign-off before release. Repeated cross-border activity "
        "to the same destination must trigger AML review under Title 31 CFR §1023."
    ),
    "large_outflow": (
        "Firm Policy 3.1 (Large Outflow): A single client outflow exceeding "
        "10% of net worth must be flagged for supervisory review. The "
        "advisor must document the client's stated purpose and confirm that "
        "the outflow is consistent with the stated investment objectives "
        "(suitability — see FINRA Rule 2111)."
    ),
    "off_hours_activity": (
        "Firm Policy 5.4 (Off-Hours Activity): Account activity between "
        "01:00 and 05:00 local time is unusual and may indicate either a "
        "scheduled autopay (acceptable) or unauthorized access (escalate). "
        "If off-hours activity is on a new merchant or beneficiary, escalate "
        "immediately to fraud and compliance."
    ),
    "repeated_new_merchant": (
        "Firm Policy 2.7 (Recurring New Beneficiary): Three or more transfers "
        "to a beneficiary not previously seen in the client's transaction "
        "history within a 30-day window requires the advisor to confirm the "
        "relationship with the client (typically a new vendor, family member, "
        "or service provider) and update the client's beneficiary registry."
    ),
    "suitability": (
        "FINRA Rule 2111 (Suitability): A recommendation must be suitable for "
        "the customer based on their investment profile -- age, financial "
        "situation, tax status, investment objectives, investment experience, "
        "investment time horizon, liquidity needs, and risk tolerance. "
        "Deviations from the stated risk profile must be documented and "
        "supervisor-approved."
    ),
    "books_and_records": (
        "SEC Rule 17a-4 (Books and Records): All electronic communications "
        "with clients (email, chat, SMS) and trading-related records must be "
        "preserved in WORM-compliant storage for a minimum of three years "
        "(first two years in immediately accessible storage)."
    ),
}


# Synonyms / aliases so the LLM can use natural language to look up policies.
_POLICY_ALIASES: dict[str, str] = {
    "wire": "cross_border_wire",
    "cross border": "cross_border_wire",
    "international transfer": "cross_border_wire",
    "kyc": "cross_border_wire",
    "aml": "cross_border_wire",
    "large transfer": "large_outflow",
    "big outflow": "large_outflow",
    "10 percent": "large_outflow",
    "off hours": "off_hours_activity",
    "night activity": "off_hours_activity",
    "early morning": "off_hours_activity",
    "new merchant": "repeated_new_merchant",
    "recurring transfer": "repeated_new_merchant",
    "unknown vendor": "repeated_new_merchant",
    "risk profile": "suitability",
    "finra 2111": "suitability",
    "communications": "books_and_records",
    "email retention": "books_and_records",
    "17a-4": "books_and_records",
}


class FirmPolicyTool:
    """Look up firm policy / regulatory rule snippets by topic.

    The agent uses this to ground its risk reasoning in specific firm rules
    rather than generic financial common-sense.
    """

    name = "firm_policy"

    def lookup(self, topic: str) -> dict:
        """Return the most relevant policy snippet for the given topic.

        Returns: {"topic": "...", "found": bool, "snippet": "..."}
        """
        if not topic:
            return {"topic": "", "found": False, "snippet": "(empty topic)"}

        normalized = topic.lower().strip()

        # Direct key match
        if normalized in _POLICY_SNIPPETS:
            return {
                "topic": normalized,
                "found": True,
                "snippet": _POLICY_SNIPPETS[normalized],
            }

        # Alias match
        for alias, key in _POLICY_ALIASES.items():
            if alias in normalized:
                return {
                    "topic": key,
                    "found": True,
                    "snippet": _POLICY_SNIPPETS[key],
                    "matched_via_alias": alias,
                }

        return {
            "topic": normalized,
            "found": False,
            "snippet": (
                "No matching firm policy found. Available topics: "
                + ", ".join(sorted(_POLICY_SNIPPETS.keys()))
            ),
        }
