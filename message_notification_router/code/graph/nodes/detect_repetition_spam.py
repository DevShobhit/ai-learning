import logging
from graph.state import RouterState
from decision.repetition_detector import check_repetition_spam

logger = logging.getLogger(__name__)

async def detect_repetition_spam(state: RouterState) -> dict:
    msg = state["message"]
    rep_spam = check_repetition_spam(msg.normalized_text, msg.user_id, state["datasets"])

    trace = state.get("node_trace", []) + ["detect_repetition_spam"]
    return {"repetition_spam": rep_spam, "node_trace": trace}
