import logging
from graph.state import RouterState, DecisionRow
from validation.invariant_checker import check_invariants
from validation.fallback_handler import produce_fallback

logger = logging.getLogger(__name__)

async def validate_output_row(state: RouterState) -> dict:
    msg = state["message"]
    act = state.get("action", "digest")
    m_type = state.get("message_type", "unknown")
    reason = state.get("reason", "Decision processed.")
    conf = state.get("confidence", 0.75)
    ev_list = state.get("evidence", [])

    ev_str = ";".join([e.message_id for e in ev_list]) if ev_list else "none"

    row = DecisionRow(
        message_id=msg.message_id,
        action=act,
        message_type=m_type,
        reason=reason,
        confidence=conf,
        evidence_message_ids=ev_str
    )

    hist_records = state["datasets"].get("message_history", [])
    history_ids = {str(r.get("message_id")) for r in hist_records}

    violations = check_invariants(row, history_ids)
    if violations:
        logger.warning(f"[validate_output_row] Invariant violations for msg={msg.message_id}: {violations}")
        clean_row = produce_fallback(msg, row, violations)
        fallback_used = True
    else:
        clean_row = row
        fallback_used = False

    trace = state.get("node_trace", []) + ["validate_output_row"]
    return {
        "action": clean_row.action,
        "message_type": clean_row.message_type,
        "reason": clean_row.reason,
        "confidence": clean_row.confidence,
        "evidence": ev_list,
        "validation_passed": len(violations) == 0,
        "fallback_used": fallback_used,
        "node_trace": trace
    }
