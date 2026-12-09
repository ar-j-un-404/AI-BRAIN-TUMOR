from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """Common interface for language-model providers."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> str:
        """Generate a text response from the language model."""
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the provider is available."""
        raise NotImplementedError