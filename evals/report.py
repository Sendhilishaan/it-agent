"""Write eval scorecards to evals/reports/ as markdown + JSON, and echo them."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def write_report(slug: str, title: str, body_md: str, data: dict | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    md = f"# {title}\n\n_generated {stamp}_\n\n{body_md}\n"
    (REPORTS_DIR / f"{slug}.md").write_text(md)
    if data is not None:
        (REPORTS_DIR / f"{slug}.json").write_text(json.dumps(data, indent=2, default=str))
    print("\n" + md)  # visible under `pytest -s`
    return REPORTS_DIR / f"{slug}.md"
