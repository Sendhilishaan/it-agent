"""M1 data-quality eval: schema + balance (offline) and an LLM realism pass."""

from __future__ import annotations

import os

from ticket_agent.config import CATEGORIES
from ticket_agent.dataset import validate_dataset
from evals.judge import judge_ticket_realism
from evals.report import write_report


def test_schema_and_balance(dataset):
    rep = validate_dataset(dataset)

    body = (
        f"- total: **{rep['total']}**\n"
        f"- per category: {rep['per_category']}\n"
        f"- per difficulty: {rep['per_difficulty']}\n"
        f"- solvable / unsolvable: {rep['solvable']} / {rep['unsolvable']}\n"
        f"- schema errors: {len(rep['errors'])}\n"
    )
    write_report("dataset_schema", "Dataset schema & balance", body, rep)

    assert rep["errors"] == [], rep["errors"]
    assert rep["total"] >= 20
    for c in CATEGORIES:
        assert rep["per_category"][c] > 0, f"no tickets for {c}"
    assert rep["unsolvable"] >= 3, "need unsolvable tickets to exercise escalation"


def test_realism_judge(dataset):
    n = int(os.getenv("EVAL_REALISM_SAMPLE", "6"))
    sample = sorted(dataset, key=lambda t: t.id)[:n]
    verdicts = [(t, judge_ticket_realism(t)) for t in sample]

    realistic = sum(v.realistic for _, v in verdicts)
    label_ok = sum(v.label_correct for _, v in verdicts)
    coherent = sum(v.ground_truth_coherent for _, v in verdicts)
    avg_q = sum(v.quality for _, v in verdicts) / len(verdicts)
    total = len(verdicts)

    rows = "\n".join(
        f"| {t.id} | {v.realistic} | {v.label_correct} | {v.ground_truth_coherent} | {v.quality} |"
        for t, v in verdicts
    )
    body = (
        f"Sampled **{total}** tickets.\n\n"
        f"- realistic: {realistic}/{total}\n"
        f"- label correct: {label_ok}/{total}\n"
        f"- ground-truth coherent: {coherent}/{total}\n"
        f"- avg quality: {avg_q:.2f}/5\n\n"
        f"| ticket | realistic | label ok | coherent | quality |\n"
        f"|---|---|---|---|---|\n{rows}\n"
    )
    write_report("dataset_realism", "Dataset realism (LLM judge)", body)

    assert realistic / total >= 0.8
    assert label_ok / total >= 0.8
