"""Interactive runner: converse with the agent as the ticket-holder.

Run: ``python -m ticket_agent.cli --text "my vpn won't connect"``
     ``python -m ticket_agent.cli --ticket-id network-001``   (from data/tickets.jsonl)
     ``python -m ticket_agent.cli --list``
"""

from __future__ import annotations

import argparse
import sys

from .dataset import load_jsonl
from .graph import build_graph
from .runner import run_ticket
from .state import new_state


def _cli_responder(payload: dict) -> str:
    if payload.get("type") == "escalation":
        print("\n=== ESCALATED TO HUMAN ===")
        print(f"reason:    {payload.get('reason')}")
        print(f"category:  {payload.get('category')} | attempts: {payload.get('attempts')}")
        print(f"ticket:    {payload.get('ticket')}")
        print("--- transcript ---")
        print(payload.get("transcript", ""))
        return input("\n[human] resolution notes (or Enter to just close): ").strip()

    print(f"\nAGENT: {payload.get('message', '')}")
    return input("you> ").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=str, help="ticket text to troubleshoot")
    ap.add_argument("--ticket-id", type=str, help="id from data/tickets.jsonl")
    ap.add_argument("--list", action="store_true", help="list dataset ticket ids and exit")
    args = ap.parse_args()

    if args.list:
        for t in load_jsonl():
            print(f"{t.id:18} [{t.category}] {t.title}")
        return 0

    if args.text:
        ticket_text, tid = args.text, "adhoc"
    elif args.ticket_id:
        match = next((t for t in load_jsonl() if t.id == args.ticket_id), None)
        if not match:
            print(f"No ticket with id {args.ticket_id}. Try --list.")
            return 1
        ticket_text, tid = f"{match.title}\n{match.body}", match.id
        print(f"[{match.category}] {match.title}")
    else:
        print("Provide --text, --ticket-id, or --list.")
        return 1

    graph = build_graph()
    final = run_ticket(graph, new_state(ticket_text, tid), _cli_responder, thread_id=tid)

    print("\n=== DONE ===")
    print(f"category: {final.get('category')} ({final.get('route_conf')})")
    print(f"status:   {final.get('status')}")
    print(f"summary:  {final.get('resolution')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
