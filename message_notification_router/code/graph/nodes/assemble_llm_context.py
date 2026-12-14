import logging
from graph.state import RouterState
from llm.context_builder import build_llm_context

logger = logging.getLogger(__name__)

async def assemble_llm_context_node(state: RouterState) -> dict:
    ctx = build_llm_context(
        message=state["message"],
        features=state["features"],
        safety_result=state["safety_result"],
        media_extracted=state.get("media_extracted"),
        evidence_items=state.get("evidence", []),
        datasets=state["datasets"]
    )

    trace = state.get("node_trace", []) + ["assemble_llm_context"]
    return {"llm_context": ctx, "node_trace": trace}
