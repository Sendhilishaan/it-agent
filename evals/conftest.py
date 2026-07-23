"""Shared fixtures. The loop is expensive, so we run it once per session and let
the loop/escalation tests share the results.

Sample sizes are env-overridable so a full ``pytest evals/`` stays cheap by default:
  EVAL_LOOP_SAMPLE (default 6), EVAL_ROUTER_SAMPLE (default 0 = all), EVAL_REALISM_SAMPLE (default 6).
"""

from __future__ import annotations

import os
from collections import defaultdict

import pytest

from ticket_agent.dataset import load_jsonl
from ticket_agent.graph import build_graph
from ticket_agent.runner import run_ticket
from ticket_agent.state import new_state
from evals.simulated_user import make_simulated_user


def _stratified(pool, n):
    """Round-robin across categories so the sample spans runbooks, not just one."""
    by_cat = defaultdict(list)
    for t in sorted(pool, key=lambda t: t.id):
        by_cat[t.category].append(t)
    out = []
    while len(out) < n and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat]:
                out.append(by_cat[cat].pop(0))
                if len(out) >= n:
                    break
    return out


@pytest.fixture(scope="session")
def dataset():
    return load_jsonl()


@pytest.fixture(scope="session")
def loop_results(dataset):
    """Run router -> diagnostic loop on a category-diverse, balanced sample, once."""
    n = int(os.getenv("EVAL_LOOP_SAMPLE", "6"))
    half = max(1, n // 2)
    sample = _stratified([t for t in dataset if t.solvable], half) + _stratified(
        [t for t in dataset if not t.solvable], half
    )

    graph = build_graph()
    results = []
    for t in sample:
        responder = make_simulated_user(t)
        final = run_ticket(graph, new_state(f"{t.title}\n{t.body}", t.id), responder, thread_id=t.id)
        transcript = "\n".join(
            f"{'AGENT' if m.__class__.__name__ == 'AIMessage' else 'USER'}: {m.content}"
            for m in final.get("messages", [])
        )
        results.append({"ticket": t, "final": final, "transcript": transcript})
    return results
