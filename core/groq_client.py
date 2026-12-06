"""
core/groq_client.py
-------------------
Shared Groq LLM client with retry logic for rate limits (HTTP 429)
and transient errors.
"""

import time
import logging
from typing import Any

from groq import Groq, RateLimitError, APIStatusError, APIConnectionError
from core.config import get_settings

logger = logging.getLogger(__name__)


def _build_client() -> Groq:
    settings = get_settings()
    return Groq(api_key=settings.groq_api_key)


# Module-level singleton – constructed lazily on first use
_client: Groq | None = None


def get_client() -> Groq:
    """Return the shared Groq client (lazy singleton)."""
    global _client
    if _client is None:
        _client = _build_client()
    return _client


def chat_with_retry(
    messages: list[dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = 2048,
    **kwargs: Any,
) -> str:
    """
    Call the Groq chat completion API with automatic retry on rate limits.

    Args:
        messages:    OpenAI-format message list.
        temperature: Sampling temperature (lower = more deterministic).
        max_tokens:  Max tokens in the completion.
        **kwargs:    Extra kwargs forwarded to `client.chat.completions.create`.

    Returns:
        The assistant message content as a plain string.

    Raises:
        RuntimeError: After exhausting all retries.
    """
    settings = get_settings()
    client = get_client()
    last_exc: Exception | None = None

    for attempt in range(1, settings.max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=settings.groq_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            content = response.choices[0].message.content
            return content or ""

        except RateLimitError as exc:
            wait = settings.retry_delay * attempt
            logger.warning(
                "Groq rate limit hit (attempt %d/%d). Waiting %.1fs before retry.",
                attempt,
                settings.max_retries,
                wait,
            )
            last_exc = exc
            time.sleep(wait)

        except APIConnectionError as exc:
            wait = settings.retry_delay * attempt
            logger.warning(
                "Groq connection error (attempt %d/%d): %s. Retrying in %.1fs.",
                attempt,
                settings.max_retries,
                exc,
                wait,
            )
            last_exc = exc
            time.sleep(wait)

        except APIStatusError as exc:
            # 5xx are retriable; 4xx (except 429) are not
            if exc.status_code >= 500:
                wait = settings.retry_delay * attempt
                logger.warning(
                    "Groq server error %s (attempt %d/%d). Retrying in %.1fs.",
                    exc.status_code,
                    attempt,
                    settings.max_retries,
                    wait,
                )
                last_exc = exc
                time.sleep(wait)
            else:
                logger.error("Groq API client error %s: %s", exc.status_code, exc)
                raise

    raise RuntimeError(
        f"Groq API call failed after {settings.max_retries} attempts: {last_exc}"
    )
