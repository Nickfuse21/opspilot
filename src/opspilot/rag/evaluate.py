"""Check the search step on questions with a known source document.

Needs no LLM, so it can run in CI and after every change to the documents.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from opspilot import config
from opspilot.rag.retrieve import retrieve

QUESTIONS = config.PROJECT_ROOT / "data" / "eval" / "questions.json"


@dataclass
class Report:
    covered: int = 0  # questions the documents answer
    found: int = 0  # ...whose document is among the passages that would be used
    uncovered: int = 0  # questions they don't answer
    refused: int = 0  # ...stopped by the similarity threshold
    misses: list[str] = field(default_factory=list)


def evaluate(path: Path = QUESTIONS) -> Report:
    report = Report()
    for case in json.loads(path.read_text(encoding="utf-8")):
        passages = retrieve(case["question"])
        used = {p.source for p in passages if p.score >= config.MIN_SIMILARITY}
        best = f"best {passages[0].source} at {passages[0].score:.2f}"
        if case["source"] is None:
            report.uncovered += 1
            if used:
                report.misses.append(f"not refused: {case['question']} ({best})")
            else:
                report.refused += 1
        else:
            report.covered += 1
            if case["source"] in used:
                report.found += 1
            else:
                report.misses.append(f"not found: {case['question']} ({best})")
    return report
