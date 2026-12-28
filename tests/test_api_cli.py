import json

import pytest
from fastapi.testclient import TestClient

from opspilot import cli
from opspilot.api.app import app
from opspilot.rag.evaluate import evaluate

client = TestClient(app)


def test_ask_over_http(kb, index):
    assert client.get("/health").json() == {"passages": 0, "llm_configured": False}
    assert client.post("/ask", json={"question": "refund"}).status_code == 503

    (kb / "refunds.md").write_text("Refunds take five days.")
    index()
    reply = client.post("/ask", json={"question": "When do refunds arrive?"}).json()
    assert reply["passages"][0]["source"] == "refunds.md"
    assert client.get("/health").json()["passages"] == 1


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_bad_questions_are_refused(question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_page_is_served():
    assert "<form>" in client.get("/").text


def test_cli(kb, index, capsys):
    assert cli.main(["ask", "refund"]) == 1
    assert "opspilot ingest" in capsys.readouterr().err
    (kb / "refunds.md").write_text("Refunds take five days.")
    index()
    assert cli.main(["ask", "When do refunds arrive?"]) == 0
    assert "[refunds.md]" in capsys.readouterr().out


def test_evaluate_counts_misses(kb, index, tmp_path):
    (kb / "refunds.md").write_text("Refunds take five days.")
    (kb / "plans.md").write_text("The Pro plan costs 49 dollars.")
    index()
    cases = [
        {"question": "When do refunds arrive?", "source": "refunds.md"},
        {"question": "Weather tomorrow?", "source": "plans.md"},
        {"question": "Weather tomorrow?", "source": None},
        {"question": "Pro plan for students?", "source": None},
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(cases))
    report = evaluate(path)
    assert (report.found, report.covered, report.refused, report.uncovered) == (1, 2, 1, 2)
    assert len(report.misses) == 2
