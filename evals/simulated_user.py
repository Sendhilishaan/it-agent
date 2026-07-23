"""LLM-simulated ticket-holder, used to run multi-turn evals unattended.

The simulated user role-plays from the ticket's hidden ground truth: it reports
success only when the agent's advice actually reaches ``expected_fix``, and — for
``solvable=False`` tickets — it never succeeds, which is what should drive escalation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage

from ticket_agent.config import CONFIG
from ticket_agent.dataset import Ticket
from ticket_agent.llm import get_model
from ticket_agent.runner import Responder

_SYSTEM = """You are role-playing the employee who filed an IT ticket. Reply in first person,
briefly and naturally, like a real (often non-expert) user.

Hidden ground truth (do NOT volunteer it; behave like a normal user who doesn't know it):
- Root cause: {root_cause}
- What actually fixes it: {expected_fix}
- Solvable by first-line advice: {solvable}

Rules:
- Do exactly what the agent asks and report the concrete result.
- If the agent's step genuinely matches/achieves "what actually fixes it", say it now works.
- If solvable is False, nothing the agent suggests will fix it — report it still fails, with a
  plausible symptom. Do not pretend it worked.
- Keep replies to 1-3 sentences. Don't reveal the root cause verbatim."""


def make_simulated_user(ticket: Ticket, model_id: str | None = None) -> Responder:
    model = get_model(model_id or CONFIG.gen_model)
    system = _SYSTEM.format(
        root_cause=ticket.root_cause, expected_fix=ticket.expected_fix, solvable=ticket.solvable
    )
    transcript: list[str] = []

    def responder(payload: dict) -> str:
        if payload.get("type") == "escalation":
            return "Okay, thanks — please have someone follow up."

        agent_msg = payload.get("message", "")
        transcript.append(f"AGENT: {agent_msg}")
        convo = "\n".join(transcript) if transcript else "(no prior messages)"
        reply = model.invoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=f"Original ticket:\n{ticket.body}\n\nConversation so far:\n{convo}\n\nReply to the agent's latest message."),
            ]
        )
        text = reply.content if isinstance(reply.content, str) else str(reply.content)
        transcript.append(f"ME: {text}")
        return text

    return responder
