"""
Thin LLM provider abstraction: eligibility_checker.py asks for a structured
response against a Pydantic schema, without caring whether it's served by
Gemini (free tier, used now) or Claude (paid, can switch to later).

Switch providers by setting LLM_PROVIDER=gemini|claude in .env.
"""

import os
import re
import time

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MAX_RETRIES = 3  # for transient 503 "high demand" server errors
RETRY_DELAY_SECONDS = 5

MAX_RATE_LIMIT_RETRIES = 3  # for 429 rate-limit errors
DEFAULT_RATE_LIMIT_DELAY_SECONDS = 15.0  # used if Gemini's error doesn't include a retryDelay

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5")


class RateLimitExceeded(Exception):
    """Raised when the provider keeps rate-limiting us past the retry budget."""


def current_model_tag() -> str:
    """Identifies the active provider+model, for cache keys and logging."""
    if LLM_PROVIDER == "gemini":
        return f"gemini:{GEMINI_MODEL}"
    return f"claude:{CLAUDE_MODEL}"


def generate_structured(system_prompt: str, user_message: str, schema: type[BaseModel]) -> BaseModel:
    """Call the configured LLM provider and return a validated instance of `schema`."""
    if LLM_PROVIDER == "gemini":
        return _generate_with_gemini(system_prompt, user_message, schema)
    if LLM_PROVIDER == "claude":
        return _generate_with_claude(system_prompt, user_message, schema)
    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER!r} (expected 'gemini' or 'claude')")


def _parse_retry_delay_seconds(error) -> float | None:
    """
    Gemini's 429 errors carry a RetryInfo detail like:
      {"error": {"details": [{"@type": ".../RetryInfo", "retryDelay": "33s"}]}}
    Returns the delay in seconds if present, else None.
    """
    details = getattr(error, "details", None)
    if not isinstance(details, dict):
        return None
    for detail in details.get("error", {}).get("details", []):
        delay = detail.get("retryDelay")
        if isinstance(delay, str):
            match = re.match(r"([\d.]+)s?$", delay)
            if match:
                return float(match.group(1))
    return None


def _generate_with_gemini(system_prompt: str, user_message: str, schema: type[BaseModel]) -> BaseModel:
    from google import genai
    from google.genai import types
    from google.genai.errors import ClientError, ServerError

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    server_error_attempts = 0
    rate_limit_attempts = 0

    while True:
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
        except ClientError as e:
            if getattr(e, "code", None) != 429:
                raise
            rate_limit_attempts += 1
            if rate_limit_attempts > MAX_RATE_LIMIT_RETRIES:
                raise RateLimitExceeded(
                    "Gemini free-tier rate limit (15 requests/min) was hit repeatedly and "
                    "didn't recover after retrying. Wait about a minute and try again."
                ) from e
            delay = _parse_retry_delay_seconds(e) or DEFAULT_RATE_LIMIT_DELAY_SECONDS
            time.sleep(delay)
        except ServerError:
            # Free-tier Gemini occasionally returns 503 "high demand" — worth a retry.
            server_error_attempts += 1
            if server_error_attempts >= MAX_RETRIES:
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
