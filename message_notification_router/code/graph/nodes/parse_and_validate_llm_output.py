import logging
from graph.state import RouterState
from llm.response_parser import parse_and_enforce

logger = logging.getLogger(__name__)

async def parse_and_validate_llm_output(state: RouterState) -> dict:
    raw_res = state.get("llm_raw_response", "")
    dec = parse_and_enforce(raw_res)

    trace = state.get("node_trace", []) + ["parse_and_validate_llm_output"]
    return {
        "llm_decision": dec,
        "action": dec.action,
        "message_type": dec.message_type,
        "confidence": dec.confidence,
        "reason": dec.reason,
        "node_trace": trace
    }
