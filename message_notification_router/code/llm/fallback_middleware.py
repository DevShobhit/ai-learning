import asyncio
import logging
from config.settings import settings
import llm.providers as providers
from llm.response_parser import parse_and_enforce
from exceptions import LLMFallbackExhaustedError, LLMError

logger = logging.getLogger(__name__)

async def invoke_with_fallback(
    prompt_text: str,
    max_retries: int = 3,
    base_delay: float = 1.0
) -> str:
    # Try NVIDIA first, then Groq
    nvidia_client = await providers.get_nvidia_client(settings.nvidia_text_model_large, settings)
    if nvidia_client:
        for attempt in range(max_retries):
            try:
                logger.debug(f"[fallback_middleware] Calling NVIDIA attempt {attempt+1}")
                res = await nvidia_client.ainvoke(prompt_text)
                return str(res.content)
            except Exception as e:
                logger.warning(f"[fallback_middleware] NVIDIA attempt {attempt+1} failed: {e}")
                await asyncio.sleep(base_delay * (2 ** attempt))

    groq_client = await providers.get_groq_client(settings.groq_text_model, settings)
    if groq_client:
        for attempt in range(max_retries):
            try:
                logger.debug(f"[fallback_middleware] Calling Groq fallback attempt {attempt+1}")
                res = await groq_client.ainvoke(prompt_text)
                return str(res.content)
            except Exception as e:
                logger.warning(f"[fallback_middleware] Groq attempt {attempt+1} failed: {e}")
                await asyncio.sleep(base_delay * (2 ** attempt))

    raise LLMFallbackExhaustedError("All LLM providers (NVIDIA & Groq) failed after retries.")
