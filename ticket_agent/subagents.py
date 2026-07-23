"""The diagnostic loop shared by every category ("subagent").

There is ONE reusable advise -> ask-user -> judge loop. A "subagent" is just this
loop specialized by a per-category system prompt + runbook. Keeping a single loop
avoids five near-identical subgraphs; per-category behavior lives in ``RUNBOOKS``.

Loop control:
- Each ``troubleshoot`` turn judges whether the user's last message means the issue
  is fixed, and proposes the next step with a self-reported confidence.
- We escalate to a human when the model flags it needs a specialist, when it is
  stuck (``stuck_streak`` low-confidence turns in a row), or when it has used up
  ``max_attempts`` advice rounds without resolving.
- "Ask the user" and "escalate" both use ``interrupt()`` so the same graph runs
  unattended in evals (answered by the simulated user) and interactively in the CLI.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from .config import CONFIG
from .llm import get_model
from .state import DiagnosticStep, TicketState

# Per-category guidance injected into the system prompt. Advisory only — the agent
# never performs actions, it tells the user what to check/do and asks for results.
RUNBOOKS: dict[str, str] = {
    "account_access": (
        "Common causes: expired password, caps lock, account lockout after failed attempts, "
        "MFA device out of sync/time drift, revoked access, wrong username/domain. "
        "Escalate for: admin-only permission grants, deprovisioned accounts, SSO backend outages."
    ),
    "network": (
        "Common causes: WiFi disconnect, VPN client not running/expired cert, DNS misconfig, "
        "airplane mode, proxy settings, captive portal, cable/dock issues. "
        "Escalate for: site-wide outages, firewall/routing changes, ISP problems."
    ),
    "hardware": (
        "Common causes: loose cables/dock, drained battery, display input source, driver issues, "
        "printer offline/queue stuck, peripheral not paired. "
        "Escalate for: physical damage, RMA/warranty, on-site replacement, component failure."
    ),
    "software": (
        "Common causes: pending update, corrupt cache/profile, missing license/entitlement, "
        "incompatible version, permissions, needs reinstall. "
        "Escalate for: software the user cannot install without admin rights, license procurement, vendor bugs."
    ),
    "general": (
        "Clarify the problem, gather details, and give the best general first-line advice. "
        "Escalate anything that clearly needs a specialist or admin action."
    ),
}

_SYSTEM_TEMPLATE = """You are an IT help-desk troubleshooting agent handling a {category} ticket.
You are ADVISORY: you never perform actions yourself. You diagnose, give the user one clear
step at a time, and ask them to report the result.

Runbook for this category:
{runbook}

Each turn, return a DiagnosticStep:
- resolved: true ONLY if the user's most recent message clearly says the problem is fixed.
- message_to_user: the next single diagnostic step or fix to try, phrased plainly, ending with
  a question asking them to report back. If resolved, give a brief confirmation/close-out.
- confidence: how confident you are this step (or the resolution) is correct (0-1).
- needs_specialist: true only if this genuinely requires a human technician or admin action
  (per the runbook's "Escalate for" notes).

Give ONE step at a time. Don't dump a checklist. Prefer the most likely fix first."""


def _system_prompt(category: str) -> str:
    return _SYSTEM_TEMPLATE.format(
        category=category, runbook=RUNBOOKS.get(category, RUNBOOKS["general"])
    )


def _conversation(state: TicketState) -> list:
    """Assemble messages for the model: system + ticket + running dialogue."""
    msgs: list = [SystemMessage(content=_system_prompt(state.get("category", "general")))]
    msgs.append(HumanMessage(content=f"Ticket:\n{state['ticket']}"))
    msgs.extend(state.get("messages", []))
    return msgs


def troubleshoot_node(state: TicketState) -> dict:
    """Produce the next diagnostic step and update loop bookkeeping."""
    model = get_model().with_structured_output(DiagnosticStep)
    step: DiagnosticStep = model.invoke(_conversation(state))

    low = step.confidence < CONFIG.agent_conf_floor
    streak = (state.get("low_conf_streak", 0) + 1) if low else 0

    return {
        "messages": [AIMessage(content=step.message_to_user)],
        "attempts": state.get("attempts", 0) + 1,
        "agent_conf": step.confidence,
        "low_conf_streak": streak,
        "status": "resolved" if step.resolved else "in_progress",
        "_needs_specialist": step.needs_specialist,
    }


def after_troubleshoot(state: TicketState) -> Literal["await_user", "escalate", "resolved"]:
    """Decide whether to loop, escalate, or finish. Resolution beats escalation."""
    if state.get("status") == "resolved":
        return "resolved"
    if state.get("_needs_specialist"):
        return "escalate"
    if state.get("low_conf_streak", 0) >= CONFIG.stuck_streak:
        return "escalate"
    if state.get("attempts", 0) >= CONFIG.max_attempts:
        return "escalate"
    return "await_user"


def await_user_node(state: TicketState) -> dict:
    """Pause for the user's reply (real human in CLI; simulated user in evals)."""
    last_ai = state["messages"][-1].content if state.get("messages") else ""
    reply = interrupt({"type": "question", "message": last_ai})
    return {"messages": [HumanMessage(content=str(reply))]}


def resolved_node(state: TicketState) -> dict:
    """Close the ticket out."""
    summary = state["messages"][-1].content if state.get("messages") else "Resolved."
    return {"status": "resolved", "resolution": str(summary)}


def escalate_node(state: TicketState) -> dict:
    """Hand off to a human with a structured payload; resume with their resolution."""
    transcript = "\n".join(
        f"{'AGENT' if isinstance(m, AIMessage) else 'USER'}: {m.content}"
        for m in state.get("messages", [])
    )
    payload = {
        "type": "escalation",
        "ticket_id": state.get("ticket_id"),
        "category": state.get("category"),
        "ticket": state.get("ticket"),
        "attempts": state.get("attempts"),
        "last_agent_confidence": state.get("agent_conf"),
        "transcript": transcript,
        "reason": (
            "needs specialist" if state.get("_needs_specialist")
            else "agent stuck (low confidence)" if state.get("low_conf_streak", 0) >= CONFIG.stuck_streak
            else "attempt threshold reached"
        ),
    }
    human_notes = interrupt(payload)
    return {"status": "escalated", "resolution": f"Escalated to human. {human_notes or ''}".strip()}
