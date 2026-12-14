import logging
from graph.state import RouterState
from safety.aggregator import ALL_DETECTORS, build_detector_input, aggregate_safety

logger = logging.getLogger(__name__)

async def run_parallel_safety_detectors(state: RouterState) -> dict:
    msg = state["message"]
    logger.debug(f"[run_parallel_safety_detectors] msg={msg.message_id}")
    inp = build_detector_input(msg, state["datasets"])

    clean_results, safety_res = await aggregate_safety(ALL_DETECTORS, inp)

    trace = state.get("node_trace", []) + ["run_parallel_safety_detectors"]
    return {
        "detection_results": clean_results,
        "safety_result": safety_res,
        "node_trace": trace
    }
