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


def _get_setting(key: str, default: str | None = None) -> str | None:
    """
    Reads a config value from Streamlit secrets (st.secrets) first — the
    only way to supply secrets on Streamlit Community Cloud, where there's
    no .env file — falling back to the environment (populated by .env via
    load_dotenv() for local runs). Safe to call outside a running
    Streamlit app (e.g. eval scripts, tests): a missing secrets.toml just
    falls through to the environment.
    """
    try:
        import streamlit as st

        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


MAX_RATE_LIMIT_RETRIES = 3  # for 429 rate-limit errors, per model
DEFAULT_RATE_LIMIT_DELAY_SECONDS = 15.0  # used if Gemini's error doesn't include a retryDelay

MAX_SERVER_ERROR_RETRIES = 3  # for transient 503 "high demand" errors, per model
SERVER_ERROR_BACKOFF_BASE_SECONDS = 2.0  # exponential: 2s, 4s, 8s

LLM_PROVIDER = _get_setting("LLM_PROVIDER", "gemini")
GEMINI_MODEL = _get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = _get_setting("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
CLAUDE_MODEL = _get_setting("CLAUDE_MODEL", "claude-haiku-4-5")


class LLMProviderUnavailable(Exception):
    """Raised when the primary model (and fallback, if configured) both
    failed after exhausting their retry budgets — caller should degrade
    gracefully rather than crash."""


class _ModelExhausted(Exception):
    """Internal: one model's retry budget ran out. Caught by the fallback wrapper."""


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


def _call_gemini_model(
    model_name: str, system_prompt: str, user_message: str, schema: type[BaseModel]
) -> BaseModel:
    """
    Calls one specific Gemini model, retrying 429s (server-suggested delay,
    falling back to a flat default) and 503s (exponential backoff: 2s, 4s,
    8s) up to their own retry budgets. Raises _ModelExhausted once both
    budgets are used up, so the caller can try a fallback model.
    """
    from google import genai
    from google.genai import types
    from google.genai.errors import ClientError, ServerError

    client = genai.Client(api_key=_get_setting("GEMINI_API_KEY"))

    rate_limit_attempts = 0
    server_error_attempts = 0

    while True:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                    temperature=0,
                ),
            )
            return schema.model_validate_json(response.text)
        except ClientError as e:
            if getattr(e, "code", None) != 429:
                raise
            rate_limit_attempts += 1
            if rate_limit_attempts > MAX_RATE_LIMIT_RETRIES:
                raise _ModelExhausted(f"{model_name}: 429 rate limit exceeded after retries") from e
            delay = _parse_retry_delay_seconds(e) or DEFAULT_RATE_LIMIT_DELAY_SECONDS
            time.sleep(delay)
        except ServerError as e:
            # Free-tier Gemini occasionally returns 503 "high demand" — worth a retry.
            server_error_attempts += 1
            if server_error_attempts > MAX_SERVER_ERROR_RETRIES:
                raise _ModelExhausted(f"{model_name}: 503 server error after retries") from e
            delay = SERVER_ERROR_BACKOFF_BASE_SECONDS * (2 ** (server_error_attempts - 1))  # 2, 4, 8
            time.sleep(delay)


def _generate_with_gemini(system_prompt: str, user_message: str, schema: type[BaseModel]) -> BaseModel:
    try:
        return _call_gemini_model(GEMINI_MODEL, system_prompt, user_message, schema)
    except _ModelExhausted as primary_error:
        fallback_model = GEMINI_FALLBACK_MODEL
        if not fallback_model or fallback_model == GEMINI_MODEL:
            raise LLMProviderUnavailable(str(primary_error)) from primary_error
        try:
            return _call_gemini_model(fallback_model, system_prompt, user_message, schema)
        except _ModelExhausted as fallback_error:
            raise LLMProviderUnavailable(
                f"primary model ({GEMINI_MODEL}) and fallback model ({fallback_model}) both failed"
            ) from fallback_error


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
