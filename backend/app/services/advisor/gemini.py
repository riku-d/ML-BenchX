"""The only module in this repository that performs a network call.

Everything else in the advisor takes a `Transport` — a callable from payload to raw
JSON text — so the rest of the layer is testable without a key, without a network, and
without the SDK installed. That is not only a testing convenience: it is what makes the
claim "nothing but the payload leaves this machine" checkable, because there is exactly
one place to check.

The API key
-----------
Read from the environment here and nowhere else. It is never returned, never logged,
never stored, never put in an exception, and never included in an API response. The
three functions that could leak it are `available()`, which answers yes or no and
nothing more; `_client()`, which hands it straight to the SDK; and `_safe_error()`,
which exists because an SDK exception can carry a request URL, and a request URL can
carry a key.
"""

from __future__ import annotations

import os
import random
import time
from typing import Any, Callable, Protocol

from app import config

__all__ = ["available", "key_present", "call_gemini", "GeminiError", "Transport",
           "Reply", "ENV_KEY"]

#: The one environment variable this product reads for a credential.
ENV_KEY = "MLBENCHX_GEMINI_API_KEY"

#: How long to wait before the single retry, before jitter.
_RETRY_BACKOFF_SECONDS = 0.75


class GeminiError(RuntimeError):
    """A call did not produce a usable answer.

    Carries a message safe to show a user and to write to the database. Anything that
    might hold the key has been through `_safe_error` first.
    """


class Reply(Protocol):
    """What a transport returns: the model's text plus what the call cost."""

    text: str
    prompt_tokens: int
    response_tokens: int


class _Reply:
    __slots__ = ("text", "prompt_tokens", "response_tokens")

    def __init__(self, text: str, prompt_tokens: int = 0, response_tokens: int = 0):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.response_tokens = response_tokens


#: A transport takes the JSON payload and returns a Reply. Tests pass a fake; the real
#: one is `call_gemini`.
Transport = Callable[[dict[str, Any]], Reply]


def key_present() -> bool:
    """Whether a key is configured. Says nothing about whether it works."""
    return bool(os.environ.get(ENV_KEY, "").strip())


def available() -> tuple[bool, str]:
    """Whether the advisor can be consulted, and if not, what to tell the user.

    The reason is written for the plan screen, not for a log: someone reading it should
    understand that nothing is broken and their plan is still trustworthy.
    """
    if not config.LLM_ENABLED:
        return False, (
            "The advisory layer is switched off, so every decision here was measured "
            "from your file."
        )
    if not key_present():
        return False, (
            "No API key is configured, so every decision here was measured from your "
            "file."
        )
    try:
        import google.genai  # noqa: F401
    except ImportError:
        return False, (
            "The Google AI client library is not installed, so every decision here was "
            "measured from your file."
        )
    return True, ""


def _safe_error(exc: BaseException) -> str:
    """An exception's message with any configured key removed.

    Not theoretical. An SDK that fails on a request will often include the request's
    URL in the exception, and the key travels in that URL as a query parameter. This
    message goes into the `advisor_calls` table and out through the API, so it is
    scrubbed at the single point where an exception becomes a string.
    """
    message = f"{type(exc).__name__}: {exc}"
    key = os.environ.get(ENV_KEY, "").strip()
    if key:
        message = message.replace(key, "[redacted]")
        # Also catch a truncated echo, which some clients produce.
        if len(key) > 8:
            message = message.replace(key[:8], "[redacted]")
    return message[:500]


def _client():
    """Build an SDK client. Separated so the key touches one expression."""
    from google import genai

    return genai.Client(api_key=os.environ[ENV_KEY])


def call_gemini(
    payload: dict[str, Any],
    *,
    model: str | None = None,
    instruction: str | None = None,
    schema: Any = None,
) -> Reply:
    """Ask Gemini about this payload and return its raw JSON text.

    One retry, and only for a failure that might be transient. A 4xx is the request
    being wrong, and sending the same wrong request again wastes a person's quota to
    get the same answer.

    ``instruction`` and ``schema`` default to the preprocessing advice the plan screen
    asks for. They are parameters so that the second question this product asks — which
    problems the file could answer, in ``advisor/problems.py`` — goes through the same
    transport, the same retry rule, the same timeout and the same error handling, rather
    than through a copy of them.

    Raises:
        GeminiError: on any failure. The caller's job is to carry on without an answer,
            not to handle a taxonomy of errors.
    """
    import json

    from google.genai import types

    from app.services.advisor.prompt import SYSTEM_INSTANCE_SCHEMA, SYSTEM_INSTRUCTION

    instruction = instruction or SYSTEM_INSTRUCTION
    schema = schema if schema is not None else SYSTEM_INSTANCE_SCHEMA
    chosen = model or config.LLM_MODEL
    client = _client()
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))

    settings = types.GenerateContentConfig(
        system_instruction=instruction,
        # Zero temperature and top_p 1: the same payload must produce the same advice,
        # or the product stops being reproducible the moment the advisor is on.
        temperature=0.0,
        top_p=1.0,
        response_mime_type="application/json",
        response_schema=schema,
        http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_SECONDS * 1000),
    )

    last: Exception | None = None
    for attempt in (1, 2):
        try:
            response = client.models.generate_content(
                model=chosen, contents=body, config=settings
            )
            usage = getattr(response, "usage_metadata", None)
            return _Reply(
                text=response.text or "",
                prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                response_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            )
        except Exception as exc:  # noqa: BLE001 - every failure is handled the same way
            last = exc
            if attempt == 2 or not _worth_retrying(exc):
                break
            # Jitter so that several datasets failing at once do not retry in lockstep.
            time.sleep(_RETRY_BACKOFF_SECONDS * (1 + random.random()))

    raise GeminiError(_safe_error(last) if last else "the call failed without an error")


def _worth_retrying(exc: BaseException) -> bool:
    """Whether this failure might go away on its own.

    Server errors and timeouts might; a rejected request will not. The status code is
    read off whichever attribute the SDK happens to expose rather than by catching a
    specific exception class, because that class has moved between SDK versions and a
    retry policy is not worth pinning a dependency over.
    """
    status = (
        getattr(exc, "code", None)
        or getattr(exc, "status_code", None)
        or getattr(getattr(exc, "response", None), "status_code", None)
    )
    if isinstance(status, int):
        return status >= 500 or status == 429
    return isinstance(exc, TimeoutError) or "timeout" in str(exc).lower()
