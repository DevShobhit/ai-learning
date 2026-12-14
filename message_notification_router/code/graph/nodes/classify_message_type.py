import logging
from graph.state import RouterState
from decision.type_classifier import classify_message_type

logger = logging.getLogger(__name__)

async def classify_message_type_node(state: RouterState) -> dict:
    msg = state["message"]
    fv = state["features"]
    s_res = state["safety_result"]
    r_spam = state["repetition_spam"]

    m_type, type_conf = classify_message_type(fv, s_res, r_spam, msg.conversation_type)

    trace = state.get("node_trace", []) + ["classify_message_type"]
    return {
        "message_type": m_type,
        "type_confidence": type_conf,
        "node_trace": trace
    }
