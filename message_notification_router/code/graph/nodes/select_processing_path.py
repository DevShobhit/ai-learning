import logging
from graph.state import RouterState

logger = logging.getLogger(__name__)

async def select_processing_path(state: RouterState) -> dict:
    msg = state["message"]
    s_res = state["safety_result"]
    fv = state["features"]

    if s_res and s_res.safety_level == 0:
        path = "veto"
    elif msg.media_type in ("image", "voice"):
        path = "media"
    elif fv and (fv.evidence_count == 0 or fv.template_match_score < 0.72):
        path = "llm_reserve"
    else:
        path = "deterministic"

    logger.debug(f"[select_processing_path] msg={msg.message_id} -> {path}")
    trace = state.get("node_trace", []) + ["select_processing_path"]
    return {"route_path": path, "processing_path": path, "node_trace": trace}
