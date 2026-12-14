import logging
from graph.state import RouterState
from decision.action_decider import decide_action

logger = logging.getLogger(__name__)

async def decide_action_deterministic(state: RouterState) -> dict:
    m_type = state["message_type"]
    fv = state["features"]
    g_res = state["gate_result"]

    action, conf = decide_action(m_type, fv, g_res)

    trace = state.get("node_trace", []) + ["decide_action_deterministic"]
    return {
        "action": action,
        "confidence": conf,
        "node_trace": trace
    }
