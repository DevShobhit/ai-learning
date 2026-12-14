import logging
from graph.state import RouterState
from evidence.confidence_calibrator import calibrate_confidence

logger = logging.getLogger(__name__)

async def calibrate_confidence_node(state: RouterState) -> dict:
    curr_conf = state.get("confidence") or 0.75
    ev = state.get("evidence", [])

    final_conf = calibrate_confidence(curr_conf, ev)

    trace = state.get("node_trace", []) + ["calibrate_confidence"]
    return {"confidence": final_conf, "node_trace": trace}
