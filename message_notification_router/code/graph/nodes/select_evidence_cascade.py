import logging
from graph.state import RouterState
from evidence.evidence_selector import select_evidence

logger = logging.getLogger(__name__)

async def select_evidence_cascade(state: RouterState) -> dict:
    msg = state["message"]
    fv = state["features"]
    idx = state["indexes"]
    ds = state["datasets"]

    ev_items = select_evidence(msg, fv, idx, ds)

    trace = state.get("node_trace", []) + ["select_evidence_cascade"]
    return {"evidence": ev_items, "node_trace": trace}
