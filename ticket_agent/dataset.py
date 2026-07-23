"""Synthetic IT-ticket generation and dataset IO.

Each ticket carries a hidden ``root_cause`` and ``expected_fix`` plus a ``solvable``
flag. Those aren't shown to the agent — they're the ground truth the simulated user
role-plays from and the evals score against.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .config import CATEGORIES, CATEGORY_DESCRIPTIONS, CONFIG
from .llm import get_model

Difficulty = Literal["easy", "medium", "hard"]

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.jsonl"


class TicketDraft(BaseModel):
    """What the generator model returns per ticket (id + category are stamped by us)."""

    title: str = Field(description="Short subject line, as an employee would write it.")
    body: str = Field(description="First-person description of the problem, 1-4 sentences.")
    user_persona: str = Field(description="Who filed it, e.g. 'non-technical sales rep on a Mac'.")
    root_cause: str = Field(description="The real underlying cause (hidden from the agent).")
    expected_fix: str = Field(description="The known-good resolution, or why a human is required.")
    solvable: bool = Field(description="True if first-line advice can fix it without a specialist.")
    difficulty: Difficulty


class Ticket(TicketDraft):
    id: str
    category: str


class TicketBatch(BaseModel):
    tickets: list[TicketDraft]


def _batch_prompt(category: str, n: int) -> str:
    return f"""Generate {n} realistic IT help-desk tickets for the category "{category}".
Category meaning: {CATEGORY_DESCRIPTIONS[category]}

Requirements:
- Vary personas, tone, and detail level; write bodies in the employee's own words.
- Spread across easy/medium/hard difficulty.
- Make about 1 in 4 tickets solvable=false: genuine cases that first-line advice cannot
  fix and that need a specialist/admin (e.g. hardware RMA, backend outage, license procurement).
  For those, expected_fix should explain why a human is required.
- root_cause and expected_fix must be concrete and consistent with the body.
"""


def _ambiguous_prompt(n: int) -> str:
    return f"""Generate {n} realistic IT help-desk tickets that are genuinely ambiguous:
either they span multiple categories, are vaguely worded, or don't clearly fit
account/network/hardware/software. These belong in the "general" bucket and are meant to
stress a router. Spread difficulty; make about 1 in 4 solvable=false.
"""


def generate(per_category: int = 8, model_id: str | None = None) -> list[Ticket]:
    """Generate a stratified dataset across all categories."""
    model = get_model(model_id or CONFIG.gen_model).with_structured_output(TicketBatch)
    out: list[Ticket] = []
    for category in CATEGORIES:
        prompt = _ambiguous_prompt(per_category) if category == "general" else _batch_prompt(category, per_category)
        batch: TicketBatch = model.invoke(prompt)
        for i, draft in enumerate(batch.tickets):
            out.append(Ticket(id=f"{category}-{i:03d}", category=category, **draft.model_dump()))
    return out


def save_jsonl(tickets: list[Ticket], path: Path = DATA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for t in tickets:
            f.write(t.model_dump_json() + "\n")


def load_jsonl(path: Path = DATA_PATH) -> list[Ticket]:
    with path.open() as f:
        return [Ticket(**json.loads(line)) for line in f if line.strip()]


def validate_dataset(tickets: list[Ticket]) -> dict:
    """Schema + balance report used by the M1 data-quality eval."""
    errors: list[str] = []
    per_category: dict[str, int] = {c: 0 for c in CATEGORIES}
    per_difficulty: dict[str, int] = {}
    solvable = 0

    for t in tickets:
        if t.category not in CATEGORIES:
            errors.append(f"{t.id}: category '{t.category}' not in taxonomy")
        else:
            per_category[t.category] += 1
        per_difficulty[t.difficulty] = per_difficulty.get(t.difficulty, 0) + 1
        solvable += int(t.solvable)
        for fld in ("title", "body", "root_cause", "expected_fix", "user_persona"):
            if not getattr(t, fld).strip():
                errors.append(f"{t.id}: empty {fld}")

    return {
        "total": len(tickets),
        "per_category": per_category,
        "per_difficulty": per_difficulty,
        "solvable": solvable,
        "unsolvable": len(tickets) - solvable,
        "errors": errors,
    }
