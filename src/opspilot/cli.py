"""Command line: opspilot ingest | ask | eval | serve."""

import argparse
import sys

from opspilot.rag.retrieve import IndexMissing


def _ask(question: str) -> int:
    from opspilot.rag.answer import answer_question

    result = answer_question(question)
    print(result.answer)
    for claim in result.claims:
        print(f'  [{claim.source}] "{claim.quote}"')
    if result.status == "passages_only":
        for passage in result.passages:
            print(f"\n[{passage.source}] (similarity {passage.score:.2f})\n{passage.text}")
    if result.withheld:
        print(f"({result.withheld} statement(s) left out: not backed by the documents)")
    return 0


def _eval() -> int:
    from opspilot.rag.evaluate import evaluate

    report = evaluate()
    print(f"Right document found: {report.found}/{report.covered}")
    print(f"Uncovered questions refused before the LLM: {report.refused}/{report.uncovered}")
    for miss in report.misses:
        print(f"  {miss}")
    return 1 if report.found < report.covered else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opspilot", description="Answers with sources.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="index the documents")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    commands.add_parser("eval", help="check the search on known questions")
    serve = commands.add_parser("serve", help="run the web page and API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    try:
        if args.command == "ingest":
            from opspilot.ingestion.ingest import ingest

            return 0 if ingest() else 1
        if args.command == "ask":
            return _ask(args.question)
        if args.command == "eval":
            return _eval()
    except IndexMissing as error:
        print(error, file=sys.stderr)
        return 1

    import uvicorn

    uvicorn.run("opspilot.api.app:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
