"""Router node: classify an incoming ticket into one category.

A dedicated, lightweight classification step (per the LangChain "router" pattern)
rather than a supervisor — the categories are known and fixed, so deterministic
dispatch is simpler and cheaper than conversational orchestration.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from .config import CATEGORY_DESCRIPTIONS, CONFIG
from .llm import get_model
from .state import RouteDecision, TicketState

_TAXONOMY = "\n".join(f"- {c}: {d}" for c, d in CATEGORY_DESCRIPTIONS.items())

ROUTER_SYSTEM = f"""You are the triage router for an IT help desk.
Classify each ticket into exactly one category:

{_TAXONOMY}

Rules:
- Choose the single best-fit category.
- Use "general" only when the ticket is genuinely ambiguous or fits nothing else.
- confidence reflects how clear the classification is (1.0 = unmistakable, 0.3 = a guess).
"""


def classify(ticket: str, model_id: str | None = None) -> RouteDecision:
    """Classify a single ticket. Exposed for the router eval harness."""
    model = get_model(model_id).with_structured_output(RouteDecision)
    decision: RouteDecision = model.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Ticket:\n{ticket}"),
        ]
    )
    return decision


def route_node(state: TicketState) -> dict:
    """Graph node: classify and, on low confidence, fall back to 'general'."""
    decision = classify(state["ticket"])
    category = decision.category
    if decision.confidence < CONFIG.route_conf_floor:
        category = "general"
    return {
        "category": category,
        "route_conf": decision.confidence,
        "route_rationale": decision.rationale,
    }
