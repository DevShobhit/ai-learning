import logging
from graph.state import RouterState
from evidence.reason_generator import generate_reason

logger = logging.getLogger(__name__)

async def generate_reason_template(state: RouterState) -> dict:
    act = state.get("action", "digest")
    m_type = state.get("message_type", "unknown")
    fv = state.get("features")
    g_res = state.get("gate_result")

    reason = generate_reason(act, m_type, fv, g_res)

    trace = state.get("node_trace", []) + ["generate_reason_template"]
    return {"reason": reason, "node_trace": trace}
