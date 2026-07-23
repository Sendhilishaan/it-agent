"""M2 router eval: accuracy, per-category precision/recall, confusion matrix,
and confidence calibration (is the router less confident when it's wrong?)."""

from __future__ import annotations

import os
from collections import defaultdict

from ticket_agent.config import CATEGORIES
from ticket_agent.router import classify
from evals.report import write_report


def _precision_recall(preds):
    stats = {}
    for c in CATEGORIES:
        tp = sum(1 for label, pred in preds if pred == c and label == c)
        fp = sum(1 for label, pred in preds if pred == c and label != c)
        fn = sum(1 for label, pred in preds if pred != c and label == c)
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        stats[c] = (precision, recall, tp + fn)
    return stats


def test_router(dataset):
    n = int(os.getenv("EVAL_ROUTER_SAMPLE", "0"))  # 0 = all
    sample = sorted(dataset, key=lambda t: t.id)
    if n:
        sample = sample[:n]

    decisions = [(t, classify(f"{t.title}\n{t.body}")) for t in sample]
    preds = [(t.category, d.category) for t, d in decisions]

    overall = sum(1 for label, pred in preds if label == pred) / len(preds)
    clear = [(label, pred) for label, pred in preds if label != "general"]
    clear_acc = sum(1 for label, pred in clear if label == pred) / len(clear)

    correct_conf = [d.confidence for t, d in decisions if d.category == t.category]
    wrong_conf = [d.confidence for t, d in decisions if d.category != t.category]
    avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")

    pr = _precision_recall(preds)
    cm = defaultdict(lambda: defaultdict(int))
    for label, pred in preds:
        cm[label][pred] += 1

    pr_rows = "\n".join(
        f"| {c} | {pr[c][0]:.2f} | {pr[c][1]:.2f} | {pr[c][2]} |" for c in CATEGORIES
    )
    header = "| actual \\ pred | " + " | ".join(CATEGORIES) + " |"
    sep = "|" + "---|" * (len(CATEGORIES) + 1)
    cm_rows = "\n".join(
        "| " + c + " | " + " | ".join(str(cm[c][p]) for p in CATEGORIES) + " |" for c in CATEGORIES
    )

    body = (
        f"Evaluated **{len(preds)}** tickets.\n\n"
        f"- overall accuracy: **{overall:.1%}**\n"
        f"- accuracy on clear (non-general) tickets: **{clear_acc:.1%}**\n"
        f"- avg confidence when correct: {avg(correct_conf):.2f} | when wrong: {avg(wrong_conf):.2f}\n\n"
        f"**Per-category**\n\n| category | precision | recall | support |\n|---|---|---|---|\n{pr_rows}\n\n"
        f"**Confusion matrix**\n\n{header}\n{sep}\n{cm_rows}\n"
    )
    write_report(
        "router",
        "Router classification",
        body,
        {"overall": overall, "clear_acc": clear_acc, "per_category": {c: pr[c] for c in CATEGORIES}},
    )

    assert clear_acc >= 0.8, f"clear-ticket accuracy {clear_acc:.2f} below 0.80"
