import logging
from graph.state import RouterState
from media.injection_scanner import scan_media_for_injections

logger = logging.getLogger(__name__)

async def scan_media_for_injections_node(state: RouterState) -> dict:
    extracted = state.get("media_extracted", "")
    risk_factors, injection_found = await scan_media_for_injections(extracted or "")

    trace = state.get("node_trace", []) + ["scan_media_for_injections"]
    return {
        "media_injection_detected": injection_found,
        "node_trace": trace
    }
