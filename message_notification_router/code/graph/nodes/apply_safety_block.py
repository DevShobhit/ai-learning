import logging
from graph.state import RouterState
from safety.veto_policy import apply_veto

logger = logging.getLogger(__name__)

async def apply_safety_block(state: RouterState) -> dict:
    msg = state["message"]
    safety_res = state["safety_result"]
    logger.debug(f"[apply_safety_block] msg={msg.message_id}")

    dec_row = apply_veto(msg, safety_res, state["indexes"])

    trace = state.get("node_trace", []) + ["apply_safety_block"]
    return {
        "action": dec_row.action,
        "message_type": dec_row.message_type,
        "reason": dec_row.reason,
        "confidence": dec_row.confidence,
        "route_path": "veto",
        "node_trace": trace
    }
