"""Assemble the full workflow: router -> diagnostic loop -> resolved / escalate.

Graph shape::

    START -> route -> troubleshoot -> (resolved | await_user | escalate)
                          ^                    |
                          +------ await_user <-+          (loop)

The router classifies once; the shared diagnostic loop (specialized per category
by prompt) then runs until the ticket resolves or escalates. A checkpointer is
required so ``interrupt()`` inside the loop can pause and resume.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .router import route_node
from .state import TicketState
from .subagents import (
    after_troubleshoot,
    await_user_node,
    escalate_node,
    resolved_node,
    troubleshoot_node,
)


def build_graph(checkpointer=None):
    """Build and compile the ticket-agent graph.

    Pass a checkpointer (defaults to in-memory) to enable interrupt/resume.
    """
    builder = StateGraph(TicketState)

    builder.add_node("route", route_node)
    builder.add_node("troubleshoot", troubleshoot_node)
    builder.add_node("await_user", await_user_node)
    builder.add_node("resolved", resolved_node)
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "route")
    builder.add_edge("route", "troubleshoot")
    builder.add_conditional_edges(
        "troubleshoot",
        after_troubleshoot,
        {"await_user": "await_user", "escalate": "escalate", "resolved": "resolved"},
    )
    builder.add_edge("await_user", "troubleshoot")
    builder.add_edge("resolved", END)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def get_compiled_graph():
    return build_graph()
