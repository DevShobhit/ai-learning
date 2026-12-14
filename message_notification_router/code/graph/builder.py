import logging
from langgraph.graph import StateGraph, END
from graph.state import RouterState

# ── Node imports ─────────────────────────────────────────────────────────────
from graph.nodes.normalize_text_and_build_indexes import normalize_text_and_build_indexes
from graph.nodes.run_parallel_safety_detectors import run_parallel_safety_detectors
from graph.nodes.combine_safety_scores import combine_safety_scores
from graph.nodes.apply_safety_block import apply_safety_block
from graph.nodes.extract_features import extract_features
from graph.nodes.detect_repetition_spam import detect_repetition_spam
from graph.nodes.classify_message_type import classify_message_type_node
from graph.nodes.evaluate_hard_gates import evaluate_hard_gates_node
from graph.nodes.select_processing_path import select_processing_path
from graph.nodes.decide_action_deterministic import decide_action_deterministic
from graph.nodes.extract_media_content import extract_media_content
from graph.nodes.scan_media_for_injections import scan_media_for_injections_node
from graph.nodes.assemble_llm_context import assemble_llm_context_node
from graph.nodes.invoke_llm_with_retry import invoke_llm_with_retry
from graph.nodes.parse_and_validate_llm_output import parse_and_validate_llm_output
from graph.nodes.select_evidence_cascade import select_evidence_cascade
from graph.nodes.calibrate_confidence import calibrate_confidence_node
from graph.nodes.generate_reason_template import generate_reason_template
from graph.nodes.validate_output_row import validate_output_row
from graph.nodes.write_output_csv import write_output_csv

logger = logging.getLogger(__name__)


def _safety_router(state: RouterState) -> str:
    """Route after safety scoring: hard veto or continue to feature extraction."""
    s_res = state.get("safety_result")
    if s_res and s_res.safety_level == 0:
        return "veto"
    return "continue"


def _processing_path_router(state: RouterState) -> str:
    """Route to deterministic, media, or llm_reserve processing path."""
    path = state.get("route_path", "llm_reserve")
    # veto is handled before this node; guard here just in case
    if path == "veto":
        return "deterministic"
    return path


def build_router_graph():
    """
    Construct and compile the full LangGraph StateGraph.

    Graph topology:
        normalize -> safety_detectors -> combine_safety
            ├─(veto)─-> apply_safety_block -> generate_reason -> validate -> write_csv -> END
            └─(safe)─-> extract_features -> repetition -> classify -> gates -> select_path
                            ├─(deterministic)─-> decide_deterministic ─┐
                            ├─(media)──────────-> extract_media -> scan_media -> assemble_llm -> llm -> parse ─┤
                            └─(llm_reserve)───-> assemble_llm ────────-> llm -> parse ──────────────────────┘
                                                                                                            ↓
                                                                               select_evidence -> calibrate -> generate_reason -> validate -> write_csv -> END
    """
    return _build_router_graph()


def build_pipeline():
    """Alias for build_router_graph() — returns the compiled LangGraph router."""
    return build_router_graph()


def _build_router_graph():
    graph = StateGraph(RouterState)

    # ── Register all nodes ───────────────────────────────────────────────────
    graph.add_node("normalize_text_and_build_indexes", normalize_text_and_build_indexes)
    graph.add_node("run_parallel_safety_detectors", run_parallel_safety_detectors)
    graph.add_node("combine_safety_scores", combine_safety_scores)
    graph.add_node("apply_safety_block", apply_safety_block)
    graph.add_node("extract_features", extract_features)
    graph.add_node("detect_repetition_spam", detect_repetition_spam)
    graph.add_node("classify_message_type", classify_message_type_node)
    graph.add_node("evaluate_hard_gates", evaluate_hard_gates_node)
    graph.add_node("select_processing_path", select_processing_path)
    graph.add_node("decide_action_deterministic", decide_action_deterministic)
    graph.add_node("extract_media_content", extract_media_content)
    graph.add_node("scan_media_for_injections", scan_media_for_injections_node)
    graph.add_node("assemble_llm_context", assemble_llm_context_node)
    graph.add_node("invoke_llm_with_retry", invoke_llm_with_retry)
    graph.add_node("parse_and_validate_llm_output", parse_and_validate_llm_output)
    graph.add_node("select_evidence_cascade", select_evidence_cascade)
    graph.add_node("calibrate_confidence", calibrate_confidence_node)
    graph.add_node("generate_reason_template", generate_reason_template)
    graph.add_node("validate_output_row", validate_output_row)
    graph.add_node("write_output_csv", write_output_csv)

    # ── Entry point and linear start ─────────────────────────────────────────
    graph.set_entry_point("normalize_text_and_build_indexes")
    graph.add_edge("normalize_text_and_build_indexes", "run_parallel_safety_detectors")
    graph.add_edge("run_parallel_safety_detectors", "combine_safety_scores")

    # ── Safety branch: veto -> fast path; safe -> feature extraction ───────────
    graph.add_conditional_edges(
        "combine_safety_scores",
        _safety_router,
        {
            "veto":     "apply_safety_block",
            "continue": "extract_features",
        }
    )

    # Veto fast path: skip evidence/confidence; go straight to reason -> validate -> write
    graph.add_edge("apply_safety_block", "generate_reason_template")

    # ── Feature pipeline ─────────────────────────────────────────────────────
    graph.add_edge("extract_features", "detect_repetition_spam")
    graph.add_edge("detect_repetition_spam", "classify_message_type")
    graph.add_edge("classify_message_type", "evaluate_hard_gates")
    graph.add_edge("evaluate_hard_gates", "select_processing_path")

    # ── Processing path branch ───────────────────────────────────────────────
    graph.add_conditional_edges(
        "select_processing_path",
        _processing_path_router,
        {
            "deterministic": "decide_action_deterministic",
            "media":         "extract_media_content",
            "llm_reserve":   "assemble_llm_context",
        }
    )

    # Media sub-path: extract -> scan -> LLM
    graph.add_edge("extract_media_content", "scan_media_for_injections")
    graph.add_edge("scan_media_for_injections", "assemble_llm_context")

    # LLM path
    graph.add_edge("assemble_llm_context", "invoke_llm_with_retry")
    graph.add_edge("invoke_llm_with_retry", "parse_and_validate_llm_output")

    # Merge: deterministic and LLM both flow into evidence selection
    graph.add_edge("decide_action_deterministic", "select_evidence_cascade")
    graph.add_edge("parse_and_validate_llm_output", "select_evidence_cascade")

    # ── Common tail ───────────────────────────────────────────────────────────
    graph.add_edge("select_evidence_cascade", "calibrate_confidence")
    graph.add_edge("calibrate_confidence", "generate_reason_template")
    graph.add_edge("generate_reason_template", "validate_output_row")
    graph.add_edge("validate_output_row", "write_output_csv")
    graph.add_edge("write_output_csv", END)

    compiled = graph.compile()
    logger.info("[builder] Router graph compiled successfully.")
    return compiled
