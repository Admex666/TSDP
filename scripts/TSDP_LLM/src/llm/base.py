from abc import ABC, abstractmethod
from typing import Optional


class BaseLLMClient(ABC):
    """Abstract base interface for all LLM backends (Gemini, Ollama, OpenRouter)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Returns the identifier of the active LLM model."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Generates a text completion for the given prompt and optional system prompt."""
