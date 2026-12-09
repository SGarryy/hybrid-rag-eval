"""Multi-provider LLM router with Gemini primary, Groq failover, and extractive fallback."""

import logging
import re
from typing import Optional

from google import genai
from google.genai import types
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from rag.config import settings
from rag.models import RetrievedChunk


logger = logging.getLogger(__name__)


def _is_configured_key(api_key: str) -> bool:
    """Return True when an API key looks populated (not empty or placeholder)."""
    return bool(api_key) and not api_key.startswith("your_")


class LLMRouter:
    """Routes grounded generation across Gemini -> Groq -> deterministic extractive fallback."""

    def __init__(
        self,
        gemini_api_key: str = settings.gemini_api_key,
        groq_api_key: str = settings.groq_api_key,
        gemini_model: str = settings.gemini_model,
        groq_model: str = settings.groq_model,
    ) -> None:
        self.gemini_api_key = gemini_api_key
        self.groq_api_key = groq_api_key
        self.gemini_model = gemini_model
        self.groq_model = groq_model

        self._gemini_client: Optional[genai.Client] = (
            genai.Client(api_key=gemini_api_key) if _is_configured_key(gemini_api_key) else None
        )
        self._groq_client: Optional[Groq] = (
            Groq(api_key=groq_api_key) if _is_configured_key(groq_api_key) else None
        )

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=2),
        stop=stop_after_attempt(2),
        reraise=True,
    )
    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Call Gemini with bounded tenacity backoff (1s -> 2s, max 2 attempts)."""
        if self._gemini_client is None:
            raise RuntimeError("Gemini API key is not configured.")

        response = self._gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """Failover call to Groq (Qwen3) when Gemini is unavailable or rate-limited."""
        if self._groq_client is None:
            raise RuntimeError("Groq API key is not configured.")

        response = self._groq_client.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        raw = (response.choices[0].message.content or "").strip()
        # Strip optional reasoning blocks if Qwen emits <think>...</think>.
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if not cleaned:
            raise RuntimeError("Groq returned an empty response.")
        return cleaned

    def _extractive_fallback(self, chunks: list[RetrievedChunk]) -> str:
        """Deterministic safety-net response quoting the top verified chunk with citation."""
        if not chunks:
            return settings.refusal_message
        top = chunks[0]
        excerpt = " ".join(top.text.split())
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rstrip() + "..."
        return (
            f"Based on the top retrieved evidence [{top.doc_id}:p{top.page_num}]: "
            f"{excerpt}"
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, str]:
        """Generate a cited answer using Gemini -> Groq -> deterministic fallback."""
        if self._gemini_client is not None:
            try:
                return self._call_gemini(system_prompt, user_prompt), "gemini"
            except Exception as exc:
                logger.warning("Gemini generation failed, failing over to Groq: %s", exc)

        if self._groq_client is not None:
            try:
                return self._call_groq(system_prompt, user_prompt), "groq"
            except Exception as exc:
                logger.warning("Groq failover failed, using extractive fallback: %s", exc)

        return self._extractive_fallback(chunks), "extractive_fallback"
