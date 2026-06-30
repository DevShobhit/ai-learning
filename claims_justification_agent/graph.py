import logging

from langgraph.graph import END, StateGraph

from models import ClaimState
from nodes import (
    analyze_images_node,
    batch_images_node,
    check_evidence_node,
    error_handler_node,
    format_output_node,
    merger_node,
    parse_claim_node,
    risk_node,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gate routing: each node checks if a blocking error occurred upstream.
# If yes, the pipeline diverts to error_handler. Otherwise it proceeds
# to the next normal node.
# ---------------------------------------------------------------------------

def _route_past_parse_claim(state: ClaimState) -> str:
    return "error_handler" if state.has_blocking_error else "analyze_images"


def _route_past_analyze_images(state: ClaimState) -> str:
    return "error_handler" if state.has_blocking_error else "batch_images"


def _route_past_batch_images(state: ClaimState) -> str:
    return "error_handler" if state.has_blocking_error else "check_evidence"


def _route_past_check_evidence(state: ClaimState) -> str:
    return "error_handler" if state.has_blocking_error else "merger"


def _route_past_merger(state: ClaimState) -> str:
    return "error_handler" if state.has_blocking_error else "risk"


def _route_past_risk(state: ClaimState) -> str:
    return "error_handler" if state.has_blocking_error else "format_output"


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------

def build_pipeline() -> StateGraph:
    """Assemble the 7-node LangGraph pipeline with error gates.

    Node order:
      1. parse_claim_node       — extract structured claims from conversation
      2. analyze_images_node    — per-image VLM analysis (1 image per call)
      3. batch_images_node      — deterministic aggregation of per-image results
      4. check_evidence_node    — deterministic evidence-requirements gate
      5. merger_node            — LLM merge signals → final verdict
      6. risk_node              — LLM risk flags + severity
      7. format_output_node     — deterministic output-row assembly

    Conditional gates after every node check for blocking errors.
    If any node sets has_blocking_error=True, the error_handler node
    is invoked instead of the next pipeline stage. The error_handler
    produces a safe-fallback OutputRow with manual_review_required flag.
    """
    workflow = StateGraph(ClaimState)

    workflow.add_node("parse_claim", parse_claim_node)
    workflow.add_node("analyze_images", analyze_images_node)
    workflow.add_node("batch_images", batch_images_node)
    workflow.add_node("check_evidence", check_evidence_node)
    workflow.add_node("merger", merger_node)
    workflow.add_node("risk", risk_node)
    workflow.add_node("format_output", format_output_node)
    workflow.add_node("error_handler", error_handler_node)

    workflow.set_entry_point("parse_claim")

    # Conditional edges with gates
    workflow.add_conditional_edges(
        "parse_claim",
        _route_past_parse_claim,
        {"analyze_images": "analyze_images", "error_handler": "error_handler"},
    )
    workflow.add_conditional_edges(
        "analyze_images",
        _route_past_analyze_images,
        {"batch_images": "batch_images", "error_handler": "error_handler"},
    )
    workflow.add_conditional_edges(
        "batch_images",
        _route_past_batch_images,
        {"check_evidence": "check_evidence", "error_handler": "error_handler"},
    )
    workflow.add_conditional_edges(
        "check_evidence",
        _route_past_check_evidence,
        {"merger": "merger", "error_handler": "error_handler"},
    )
    workflow.add_conditional_edges(
        "merger",
        _route_past_merger,
        {"risk": "risk", "error_handler": "error_handler"},
    )
    workflow.add_conditional_edges(
        "risk",
        _route_past_risk,
        {"format_output": "format_output", "error_handler": "error_handler"},
    )

    # Terminal edges
    workflow.add_edge("format_output", END)
    workflow.add_edge("error_handler", END)

    logger.info("graph: 7-node pipeline built")
    return workflow.compile()


def run_pipeline(state: ClaimState) -> ClaimState:
    """Execute the full pipeline for a single claim.

    Builds the graph, invokes it with the initial state, and returns
    the final state containing output_row and any error information.
    LangGraph returns a dict from invoke() with Pydantic state, so
    we reconstruct the ClaimState object for typed access.
    """
    app = build_pipeline()
    result_dict = app.invoke(state)
    return ClaimState(**result_dict)


def generate_mermaid_diagram():
    app = build_pipeline()
    mermaid_code = app.get_graph().draw_mermaid()

    with open("claim_verification_workflow.mmd", "w", encoding="utf-8") as f:
        f.write(mermaid_code)


if __name__ == "__main__":
    generate_mermaid_diagram()
