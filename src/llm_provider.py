"""
Thin LLM provider abstraction: eligibility_checker.py asks for a structured
response against a Pydantic schema, without caring whether it's served by
Gemini (free tier, used now) or Claude (paid, can switch to later).

Switch providers by setting LLM_PROVIDER=gemini|claude in .env.
"""

import os
import time

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5")


def generate_structured(system_prompt: str, user_message: str, schema: type[BaseModel]) -> BaseModel:
    """Call the configured LLM provider and return a validated instance of `schema`."""
    if LLM_PROVIDER == "gemini":
        return _generate_with_gemini(system_prompt, user_message, schema)
    if LLM_PROVIDER == "claude":
        return _generate_with_claude(system_prompt, user_message, schema)
    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER!r} (expected 'gemini' or 'claude')")


def _generate_with_gemini(system_prompt: str, user_message: str, schema: type[BaseModel]) -> BaseModel:
    from google import genai
    from google.genai import types
    from google.genai.errors import ServerError

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                ),
            )
            return schema.model_validate_json(response.text)
        except ServerError:
            # Free-tier Gemini occasionally returns 503 "high demand" — worth a retry.
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(RETRY_DELAY_SECONDS)


def _generate_with_claude(system_prompt: str, user_message: str, schema: type[BaseModel]) -> BaseModel:
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.parse(
        model=CLAUDE_MODEL,
        max_tokens=4096,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
        output_format=schema,
    )
    return response.parsed_output
