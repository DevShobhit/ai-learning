from typing import Optional

from langchain_nvidia_ai_endpoints import ChatNVIDIA

import config


class LLMFactory:
    """Singleton factory for ChatNVIDIA LLM instances.

    Lazily initializes text and vision models on first access.
    """

    _text_llm: Optional[ChatNVIDIA] = None
    _vision_llm: Optional[ChatNVIDIA] = None

    @classmethod
    def _build_llm(cls, model: str, temperature: float, **extra: object) -> ChatNVIDIA:
        kwargs: dict = {
            "model": model,
            "temperature": temperature,
            **extra,
        }
        if config.NVIDIA_API_KEY:
            kwargs["nvidia_api_key"] = config.NVIDIA_API_KEY
        if config.NVIDIA_BASE_URL:
            kwargs["base_url"] = config.NVIDIA_BASE_URL
        return ChatNVIDIA(**kwargs)

    @classmethod
    def get_text_llm(cls) -> ChatNVIDIA:
        if cls._text_llm is None:
            cls._text_llm = cls._build_llm(config.TEXT_MODEL, config.TEXT_TEMPERATURE)
        return cls._text_llm

    @classmethod
    def get_vision_llm(cls) -> ChatNVIDIA:
        if cls._vision_llm is None:
            cls._vision_llm = cls._build_llm(
                config.VISION_MODEL, config.VISION_TEMPERATURE, max_tokens=2048
            )
        return cls._vision_llm

    @classmethod
    def reset(cls) -> None:
        cls._text_llm = None
        cls._vision_llm = None


# ------------------------------------------------------------------
# Module-level convenience functions (backward-compatible API)
# ------------------------------------------------------------------

def get_text_llm() -> ChatNVIDIA:
    return LLMFactory.get_text_llm()


def get_vision_llm() -> ChatNVIDIA:
    return LLMFactory.get_vision_llm()
