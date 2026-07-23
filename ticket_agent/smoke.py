"""M0 smoke test: confirm config loads, the graph compiles, and (if a key is
present) a single Claude call round-trips.

Run: ``python -m ticket_agent.smoke``
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    from .config import CATEGORIES, CONFIG

    print(f"Categories: {CATEGORIES}")
    print(f"Agent model: {CONFIG.agent_model} | Gen model: {CONFIG.gen_model}")

    # Graph compiles without hitting the network.
    try:
        from .graph import build_graph

        build_graph()
        print("Graph compiles: OK")
    except Exception as exc:  # pragma: no cover - surfaced to the user
        print(f"Graph compile FAILED: {exc}")
        return 1

    # Live API check is optional so M0 can pass offline.
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set - skipping live API check.")
        print("Smoke test PASSED (offline).")
        return 0

    from langchain_core.messages import HumanMessage

    from .llm import get_model

    model = get_model()
    reply = model.invoke([HumanMessage(content="Reply with the single word: pong")])
    text = reply.content if isinstance(reply.content, str) else str(reply.content)
    print(f"Live API reply: {text.strip()!r}")
    print("Smoke test PASSED (live).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
