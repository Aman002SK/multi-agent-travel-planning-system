"""
core/config.py
--------------
Loads and validates environment configuration.
Validates the requested Groq model against the live /models endpoint at startup.
"""

import os
import sys
import logging
from functools import lru_cache
from dotenv import load_dotenv
import httpx

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Known Groq free-tier models (fallback list used when API is unreachable)
# ---------------------------------------------------------------------------
KNOWN_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama3-8b-8192",
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
    "gemma-7b-it",
]

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class Settings:
    """Application-wide settings loaded from environment variables."""

    def __init__(self) -> None:
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "")
        self.groq_model: str = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        self.api_host: str = os.getenv("API_HOST", "0.0.0.0")
        self.api_port: int = int(os.getenv("API_PORT", "8000"))
        self.log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
        self.max_retries: int = int(os.getenv("MAX_RETRIES", "3"))
        self.retry_delay: float = float(os.getenv("RETRY_DELAY_SECONDS", "2.0"))

        self._validate()

    def _validate(self) -> None:
        if not self.groq_api_key:
            logger.warning(
                "GROQ_API_KEY is not set. "
                "Set it in .env or as an environment variable before running."
            )
        self._validate_model()

    def _validate_model(self) -> None:
        """
        Attempt to validate the chosen model against the live Groq /models API.
        Falls back gracefully if the API is unreachable (e.g., offline dev).
        """
        if not self.groq_api_key:
            logger.warning(
                "Skipping live model validation – GROQ_API_KEY not configured."
            )
            return

        try:
            resp = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {self.groq_api_key}"},
                timeout=10.0,
            )
            if resp.status_code == 200:
                available = [m["id"] for m in resp.json().get("data", [])]
                if self.groq_model not in available:
                    logger.warning(
                        "Model '%s' not found in Groq API. "
                        "Available: %s. Falling back to '%s'.",
                        self.groq_model,
                        available,
                        DEFAULT_MODEL,
                    )
                    self.groq_model = DEFAULT_MODEL
                else:
                    logger.info("Model '%s' validated against Groq API.", self.groq_model)
            else:
                logger.warning(
                    "Groq /models returned HTTP %s – skipping validation.",
                    resp.status_code,
                )
        except Exception as exc:
            logger.warning("Could not reach Groq API for model validation: %s", exc)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()
