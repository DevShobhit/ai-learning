import logging
from config.settings import Settings
from graph.state import LLMDecision

logger = logging.getLogger(__name__)

async def get_nvidia_client(model_name: str, settings: Settings):
    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
        return ChatNVIDIA(model=model_name, nvidia_api_key=settings.nvidia_api_key, temperature=0.0)
    except Exception as e:
        logger.warning(f"[providers] Failed to initialize ChatNVIDIA: {e}")
        return None

async def get_groq_client(model_name: str, settings: Settings):
    try:
        from langchain_groq import ChatGroq
        return ChatGroq(model=model_name, groq_api_key=settings.groq_api_key, temperature=0.0)
    except Exception as e:
        logger.warning(f"[providers] Failed to initialize ChatGroq: {e}")
        return None
