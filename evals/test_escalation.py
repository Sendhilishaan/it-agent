"""M5 escalation eval: treat escalate-vs-resolve as a binary classifier over
unsolvable (positive) vs solvable (negative) tickets, and assert the loop always
terminates within the attempt threshold (no infinite loops)."""

from __future__ import annotations

from ticket_agent.config import CONFIG
from evals.report import write_report


def test_escalation_decision(loop_results):
    escalated = lambda r: r["final"]["status"] == "escalated"
    unsolv = lambda r: not r["ticket"].solvable

    tp = sum(1 for r in loop_results if unsolv(r) and escalated(r))
    fp = sum(1 for r in loop_results if not unsolv(r) and escalated(r))
    fn = sum(1 for r in loop_results if unsolv(r) and not escalated(r))

    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0

    body = (
        f"Escalation as a classifier (positive = should escalate / unsolvable):\n\n"
        f"- precision: **{precision:.0%}** (of escalations, how many were genuinely unsolvable)\n"
        f"- recall: **{recall:.0%}** (of unsolvable tickets, how many were escalated)\n"
        f"- tp={tp} fp={fp} fn={fn}\n"
    )
    write_report("escalation", "Escalation decision", body, {"precision": precision, "recall": recall})

    assert recall >= 0.6, f"escalation recall {recall:.2f} below 0.60"


def test_loop_always_terminates(loop_results):
    for r in loop_results:
        tid = r["ticket"].id
        assert r["final"]["attempts"] <= CONFIG.max_attempts, f"{tid} exceeded max_attempts"
        assert r["final"]["status"] in ("resolved", "escalated"), f"{tid} did not terminate"
