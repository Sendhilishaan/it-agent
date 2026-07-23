"""Drive a compiled graph through its interrupts with a pluggable responder.

The same driver powers the CLI (responder reads stdin) and the evals (responder
is the LLM simulated user), so the interrupt/resume plumbing lives in one place.
"""

from __future__ import annotations

from typing import Callable

from langgraph.types import Command

from .state import TicketState

# A responder receives the interrupt payload (a dict) and returns the user's reply.
Responder = Callable[[dict], str]


def run_ticket(
    graph,
    initial: TicketState,
    responder: Responder,
    thread_id: str = "run",
    max_turns: int = 25,
) -> dict:
    """Run a ticket to completion, answering each interrupt via ``responder``.

    Returns the final graph state values.
    """
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial, config)

    turns = 0
    while "__interrupt__" in result and turns < max_turns:
        payload = result["__interrupt__"][0].value
        reply = responder(payload if isinstance(payload, dict) else {"message": str(payload)})
        result = graph.invoke(Command(resume=reply), config)
        turns += 1

    return graph.get_state(config).values
