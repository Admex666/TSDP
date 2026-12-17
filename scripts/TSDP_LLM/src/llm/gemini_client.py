import time
from typing import Any, Dict, List, Optional

import requests

from src.config import settings
from src.llm.base import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """Google AI Studio Gemini REST API client."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    RETRYABLE_STATUS_CODES = {429, 503}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        timeout: int = 20,
        max_retries: int = 1,
        backoff_base_seconds: float = 0.5,
    ):
        resolved_key = (api_key if api_key is not None else settings.GEMINI_API_KEY).strip()
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in .env or pass api_key explicitly."
            )

        self._api_key = resolved_key
        self._model = (model or settings.GEMINI_MODEL).strip()
        raw_fallbacks = (
            fallback_models
            if fallback_models is not None
            else (settings.gemini_fallback_models_list if model is None else [])
        )
        self._fallback_models = [m for m in raw_fallbacks if m and m != self._model]
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Calls Google AI Studio generateContent endpoint (with fallback models) and returns the generated text."""
        models_to_try = [self._model, *self._fallback_models]
        last_error: Optional[Exception] = None

        for target_model in models_to_try:
            try:
                return self._generate_with_model(
                    target_model=target_model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
            except RuntimeError as exc:
                last_error = exc
                continue

        if last_error is not None:
            raise last_error
        raise RuntimeError("Gemini API request failed.")

    def _generate_with_model(
        self,
        target_model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        url = f"{self.BASE_URL}/{target_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        payload: Dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": temperature,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}],
            }

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = RuntimeError(f"Gemini API request failed ({target_model}): {type(exc).__name__}")
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2 ** attempt))
                    continue
                raise last_error from exc

            if response.status_code == 200:
                return self._extract_text(response.json())

            if response.status_code in self.RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                delay = self._get_retry_delay(response, attempt)
                time.sleep(delay)
                continue

            detail = self._extract_error_detail(response)
            raise RuntimeError(f"Gemini API error ({target_model}, HTTP {response.status_code}): {detail}")

        if last_error is not None:
            raise last_error
        raise RuntimeError("Gemini API request failed after retries.")

    def _get_retry_delay(self, response: requests.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.1, min(float(retry_after), 15.0))
            except ValueError:
                pass
        return self.backoff_base_seconds * (2 ** attempt)

    @staticmethod
    def _extract_error_detail(response: requests.Response) -> str:
        try:
            data = response.json()
            message = data.get("error", {}).get("message")
            if message:
                return str(message)
        except Exception:
            pass
        return response.reason or "Unknown error"

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback", {})
            block_reason = feedback.get("blockReason")
            if block_reason:
                raise RuntimeError(f"Gemini API blocked the prompt (reason: {block_reason}).")
            raise RuntimeError("Gemini API returned no candidates.")

        parts = candidates[0].get("content", {}).get("parts") or []
        text_chunks = [part["text"] for part in parts if isinstance(part, dict) and "text" in part]
        result = "".join(text_chunks).strip()
        if not result:
            finish_reason = candidates[0].get("finishReason", "UNKNOWN")
            raise RuntimeError(f"Gemini API returned empty content (finishReason: {finish_reason}).")
        return result
