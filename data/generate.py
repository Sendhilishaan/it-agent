"""CLI: generate the synthetic ticket dataset.

Run from repo root: ``python data/generate.py --per-category 8``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ticket_agent.dataset import DATA_PATH, generate, save_jsonl, validate_dataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=8)
    ap.add_argument("--out", type=Path, default=DATA_PATH)
    args = ap.parse_args()

    print(f"Generating ~{args.per_category} tickets per category...")
    tickets = generate(per_category=args.per_category)
    save_jsonl(tickets, args.out)

    report = validate_dataset(tickets)
    print(f"Wrote {report['total']} tickets to {args.out}")
    print(f"  per category:   {report['per_category']}")
    print(f"  per difficulty: {report['per_difficulty']}")
    print(f"  solvable/unsolvable: {report['solvable']}/{report['unsolvable']}")
    if report["errors"]:
        print(f"  VALIDATION ERRORS ({len(report['errors'])}):")
        for e in report["errors"][:10]:
            print(f"    - {e}")
        return 1
    print("Dataset validation: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
