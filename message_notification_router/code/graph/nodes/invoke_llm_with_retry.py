import json
import logging
from pathlib import Path
import yaml
from graph.state import RouterState
from llm.llm_cache import LLMCache
from llm.response_parser import parse_and_enforce
from llm.fallback_middleware import invoke_with_fallback
from config.settings import settings

logger = logging.getLogger(__name__)
llm_cache = LLMCache(settings.cache_dir)

# Load prompt YAML once at module load - path is relative to this file's location.
_PROMPT_PATH = Path(__file__).parent.parent.parent / "llm" / "prompts" / "routing_decision_v1.yaml"

def _load_prompt() -> tuple[str, str]:
    """Return (system_prompt, user_prompt_template) from the versioned YAML."""
    data = yaml.safe_load(_PROMPT_PATH.read_text(encoding="utf-8"))
    return data["system_prompt"], data["user_prompt_template"]

_SYS_PROMPT, _USER_TMPL = _load_prompt()


async def invoke_llm_with_retry(state: RouterState) -> dict:
    """
    Node: invoke_llm_with_retry
    Check LLM disk cache first. On miss, call NVIDIA->Groq with exponential
    backoff via fallback_middleware. On total failure, emit a safe digest default.
    """
    ctx = state["llm_context"]
    msg = state["message"]

    # Slot-fill user prompt with context sections
    user_prompt = (
        _USER_TMPL
        .replace("{{ user_section }}", ctx.user_section)
        .replace("{{ group_section }}", ctx.group_section)
        .replace("{{ business_section }}", ctx.business_section)
        .replace("{{ safety_section }}", ctx.safety_section)
        .replace("{{ evidence_section }}", ctx.evidence_section)
        .replace("{{ message_section }}", ctx.message_section)
    )
    full_prompt = f"System: {_SYS_PROMPT}\n\nUser: {user_prompt}"

    # Cache check - keyed by content hash, not message ID
    cached_dec = llm_cache.get(full_prompt, settings.nvidia_text_model_large)
    if cached_dec:
        logger.debug(f"[invoke_llm_with_retry] msg={msg.message_id} cache HIT")
        trace = state.get("node_trace", []) + ["invoke_llm_with_retry"]
        return {
            "llm_raw_response": cached_dec.model_dump_json(),
            "llm_cache_hit": True,
            "node_trace": trace,
        }

    logger.debug(f"[invoke_llm_with_retry] msg={msg.message_id} cache MISS - calling LLM")
    cache_hit = False
    try:
        raw_res = await invoke_with_fallback(full_prompt)
        # Store successful response in cache
        try:
            parsed = parse_and_enforce(raw_res)
            llm_cache.set(full_prompt, settings.nvidia_text_model_large, parsed)
        except Exception as cache_err:
            logger.warning(f"[invoke_llm_with_retry] Cache write skipped: {cache_err}")
    except Exception as exc:
        logger.warning(f"[invoke_llm_with_retry] msg={msg.message_id} all LLM providers failed: {exc}")
        raw_res = json.dumps({
            "action": "digest",
            "message_type": "unknown",
            "reason": "LLM unavailable; safe default applied.",
            "confidence": 0.75,
            "evidence_message_ids": [],
        })

    trace = state.get("node_trace", []) + ["invoke_llm_with_retry"]
    return {
        "llm_raw_response": raw_res,
        "llm_cache_hit": cache_hit,
        "node_trace": trace,
    }
