import logging
from graph.state import RouterState
from decision.gate_evaluator import evaluate_gates

logger = logging.getLogger(__name__)

async def evaluate_hard_gates_node(state: RouterState) -> dict:
    fv = state["features"]
    m_type = state["message_type"]

    gate_res = evaluate_gates(fv, m_type)

    trace = state.get("node_trace", []) + ["evaluate_hard_gates"]
    return {"gate_result": gate_res, "node_trace": trace}
