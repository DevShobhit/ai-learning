import logging
from graph.state import RouterState

logger = logging.getLogger(__name__)

async def combine_safety_scores(state: RouterState) -> dict:
    """
    Node: combine_safety_scores
    Safety aggregation (probabilistic OR) is already done in run_parallel_safety_detectors.
    This node is a named checkpoint that surfaces the safety level for the conditional edge
    that decides veto vs. continue.
    """
    msg = state["message"]
    s_res = state.get("safety_result")
    level = s_res.safety_level if s_res else 3

    risk_val = s_res.risk_score if s_res else 0.0
    logger.debug(f"[combine_safety_scores] msg={msg.message_id} safety_level={level} risk_score={risk_val:.3f}")

    trace = state.get("node_trace", []) + ["combine_safety_scores"]
    return {"node_trace": trace}
