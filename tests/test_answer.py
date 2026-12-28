import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from google import genai

from opspilot import config, llm_client
from opspilot.rag import answer
from opspilot.rag.answer import answer_question, is_supported

PASSAGE = "Customers may request a full refund within **30 days** of purchase.\nCard refunds take **5 to 7\nbusiness days**."


@pytest.mark.parametrize(
    "text, quote, ok",
    [
        ("You have 30 days.", "full refund within 30 days", True),
        ("It takes 5 to 7 business days.", "take 5 to 7 business days", True),  # over a line break
        ("You have 60 days.", "full refund within 60 days", False),  # quote not in the passage
        ("You have 60 days.", "full refund within 30 days", False),  # figure not in the quote
        ("Refunds are possible.", "refund", False),  # too short to prove anything
        ("Refunds are possible.", "", False),
        ("It takes 7 days.", "7 business day", False),  # cut in the middle of a word
    ],
)
def test_is_supported(text, quote, ok):
    assert is_supported(text, quote, PASSAGE) is ok


@pytest.fixture
def refunds(kb, index):
    (kb / "refunds.md").write_text(PASSAGE)
    index()


def reply_with(monkeypatch, *claims):
    draft = answer._Draft.model_validate({"claims": list(claims)})
    monkeypatch.setattr(answer, "generate_json", lambda *_: draft)


GOOD = {"text": "You have 30 days.", "passage": 1, "quote": "full refund within **30 days**"}


def test_answer_carries_source_and_quote(refunds, monkeypatch):
    reply_with(monkeypatch, GOOD)
    result = answer_question("How many days for a refund?")
    assert result.status == "answered"
    assert result.answer == "You have 30 days."
    assert result.claims[0].quote == "full refund within 30 days"
    assert (result.claims[0].source, result.withheld) == ("refunds.md", 0)


@pytest.mark.parametrize(
    "bad",
    [
        {"text": "Gift cards too.", "passage": 1, "quote": "gift cards are refunded"},
        {"text": "You have 30 days.", "passage": 9, "quote": "full refund within 30 days"},
        {"text": "You have 30 days.", "passage": 0, "quote": "full refund within 30 days"},
    ],
)
def test_unbacked_claims_are_withheld(refunds, monkeypatch, bad):
    reply_with(monkeypatch, GOOD, bad)
    result = answer_question("How many days for a refund?")
    assert (len(result.claims), result.withheld) == (1, 1)

    reply_with(monkeypatch, bad)
    result = answer_question("How many days for a refund?")
    assert (result.status, result.withheld) == ("not_found", 1)
    assert bad["text"] not in result.answer


def test_question_outside_the_documents_never_reaches_the_llm(refunds, monkeypatch):
    monkeypatch.setattr(answer, "generate_json", lambda *_: pytest.fail("LLM was called"))
    assert answer_question("Weather tomorrow?").status == "not_found"


def test_without_a_key_the_passages_are_returned(refunds):
    result = answer_question("How many days for a refund?")
    assert result.status == "passages_only"
    assert result.passages[0].source == "refunds.md"


@pytest.fixture
def gemini(monkeypatch):
    """The real SDK, pointed at a local server that plays Gemini."""
    seen, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, text = replies.pop(0)
            part = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}
            body = json.dumps(part if status == 200 else {"error": {"code": status}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = genai.Client(
        api_key="test", http_options={"base_url": f"http://127.0.0.1:{server.server_port}"}
    )
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(llm_client, "_client", lambda: client)
    yield seen, replies
    server.shutdown()


def test_gemini_request_and_reply(refunds, gemini):
    seen, replies = gemini
    replies.append((200, json.dumps({"claims": [GOOD]})))
    result = answer_question("How many days for a refund?")
    assert result.status == "answered"
    assert result.claims[0].source == "refunds.md"
    sent = seen[0]
    assert "within **30 days**" in sent["contents"][0]["parts"][0]["text"]
    assert sent["generationConfig"]["responseMimeType"] == "application/json"


@pytest.mark.parametrize("reply", [(429, ""), (400, ""), (200, "not json")])
def test_failed_llm_call_still_returns_the_passages(refunds, gemini, reply):
    gemini[1].extend([reply] * 6)
    result = answer_question("How many days for a refund?")
    assert result.status == "passages_only"
    assert result.passages
