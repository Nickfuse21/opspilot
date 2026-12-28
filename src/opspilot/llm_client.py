"""The one place that talks to Gemini."""

from functools import lru_cache
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from opspilot import config

Reply = TypeVar("Reply", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    """No key is set, the call failed, or the reply could not be read."""


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    return genai.Client(
        api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=30_000)
    )


def generate_json(instructions: str, prompt: str, schema: type[Reply]) -> Reply:
    """Ask Gemini for a reply in the shape of `schema`. Raises LLMUnavailable."""
    if not config.GEMINI_API_KEY:
        raise LLMUnavailable("GEMINI_API_KEY is not set")
    try:
        response = _client().models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0,
            ),
        )
        return schema.model_validate_json(response.text or "")
    except Exception as error:  # network, quota, blocked or malformed reply
        raise LLMUnavailable(
            f"Gemini did not give a usable reply ({type(error).__name__})"
        ) from error
