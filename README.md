# OpsPilot

A support copilot that answers questions from your own documents and shows the line each
answer came from. When the documents don't cover a question, it says so and leaves it to a
person.

> Portfolio project, built in phases. Taking actions in other systems, with human approval
> before any write, is planned and not built yet.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -e .
cp .env.example .env      # add your GEMINI_API_KEY for written answers

opspilot ingest                                     # index data/knowledge_base/*.md
opspilot ask "How long do I have to ask for a refund?"
opspilot serve                                      # web page and API on http://127.0.0.1:8000
```

It runs on a CPU, and uses a GPU when PyTorch finds one. Without a Gemini key it still
searches, and returns the closest passages instead of a written answer.

Point `OPSPILOT_KB_DIR` at a folder of Markdown files to use your own documents, and run
`opspilot ingest` again after every change. Text you delete leaves the index too.

## How an answer is made

1. **Search.** The question is compared with every passage. If nothing is close enough, the
   answer is "not in the documents" and the LLM is never called.
2. **Draft.** Gemini gets the closest passages and must return each fact with a quote that
   proves it.
3. **Check.** Each quote is looked up, word for word, in the passage it names, and every
   figure in the statement must be in the quote. A statement that fails is left out, and the
   reply says how many were.

The check catches invented sources, invented quotes and altered figures. It does not catch a
real quote that is misread in words, so the quote is always shown next to the statement.

## API

`POST /ask` with `{"question": "..."}` returns:

| field | meaning |
| --- | --- |
| `status` | `answered`, `not_found`, or `passages_only` (no key, or Gemini did not reply) |
| `answer` | the text to show |
| `claims` | each statement with its `source` file and `quote` |
| `withheld` | statements left out because they failed the check |
| `passages` | what the search found, with similarity scores |

`GET /health` tells how many passages are indexed and whether a key is set. Interactive docs
are at `/docs`. There is no sign-in, so the server listens on your own machine only unless
you pass `--host`.

## Search quality

`opspilot eval` runs 26 sample questions (`data/eval/questions.json`) through the search step:

- 17 of 17 questions the documents answer: the right document is found.
- 8 of 9 questions they don't answer: refused before the LLM. The ninth, about paying with
  bitcoin, is close enough to the refund page to go on to the LLM.

This is a small set on four short sample documents, and the similarity threshold was chosen
on it. Write your own questions before relying on it for your documents. The written answers
themselves have not been scored.

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

Python 3.11+ · Gemini · sentence-transformers · Chroma · FastAPI. See [NOTES.md](NOTES.md)
for the learning log.
