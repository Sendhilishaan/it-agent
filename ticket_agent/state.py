"""Shared graph state and structured LLM-output schemas.

The same ``TicketState`` flows through the router, the per-category subagents,
and the escalation node. Subagents differ only by prompt, not by state shape.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from .config import CATEGORIES

Category = str  # one of config.CATEGORIES
Status = Literal["in_progress", "resolved", "escalated"]


class TicketState(TypedDict, total=False):
    """State carried through the whole graph."""

    ticket_id: str
    ticket: str

    category: Category
    route_conf: float
    route_rationale: str

    messages: Annotated[list[AnyMessage], add_messages]

    attempts: int            # advice rounds delivered so far
    agent_conf: float
    low_conf_streak: int
    _needs_specialist: bool  # transient: set by troubleshoot, read by the routing edge

    status: Status
    resolution: str          # closing summary or human-handoff notes


# --- Structured outputs the LLM is asked to return -------------------------


class RouteDecision(BaseModel):
    """Router classification result."""

    category: Literal[tuple(CATEGORIES)] = Field(  # type: ignore[valid-type]
        description="Best-fit category for the ticket."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="0-1 confidence in the category.")
    rationale: str = Field(description="One sentence explaining the choice.")


class DiagnosticStep(BaseModel):
    """One turn of the troubleshooting loop.

    Fields carry defaults so an occasional omitted field from the model degrades
    gracefully (keep helping / neutral confidence) instead of crashing the graph.
    """

    resolved: bool = Field(
        default=False,
        description="True only if the user's last message indicates the problem is fixed.",
    )
    message_to_user: str = Field(
        default="Could you share a bit more detail about what you're seeing so I can help further?",
        description=(
            "What to say to the user this turn: the next diagnostic step or advice, "
            "and a question asking them to report the result. If resolved=True, a short "
            "confirmation/close-out instead."
        ),
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence that this step (or the resolution) is correct.",
    )
    needs_specialist: bool = Field(
        default=False,
        description="True if this genuinely requires a human technician (hardware RMA, on-site, admin-only action).",
    )


def new_state(ticket: str, ticket_id: str = "adhoc") -> TicketState:
    """Build a fresh state for a ticket."""
    return TicketState(
        ticket_id=ticket_id,
        ticket=ticket,
        messages=[],
        attempts=0,
        agent_conf=0.0,
        low_conf_streak=0,
        status="in_progress",
        resolution="",
    )
