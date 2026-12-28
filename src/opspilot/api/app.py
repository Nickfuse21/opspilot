"""HTTP API and the one-page web app on top of it."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from opspilot import config
from opspilot.rag.answer import Answer, answer_question
from opspilot.rag.retrieve import IndexMissing, count_passages

app = FastAPI(title="OpsPilot", description="Answers from your documents, with the source lines.")


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health() -> dict:
    return {"passages": count_passages(), "llm_configured": bool(config.GEMINI_API_KEY)}


@app.post("/ask")
def ask(body: Question) -> Answer:
    try:
        return answer_question(body.question)
    except IndexMissing as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
