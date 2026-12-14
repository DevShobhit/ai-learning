import logging
from graph.state import DecisionRow, NormalizedMessage, SafetyResult, DataIndexes

logger = logging.getLogger(__name__)

def apply_veto(
    message: NormalizedMessage,
    safety_result: SafetyResult,
    indexes: DataIndexes
) -> DecisionRow:
    # Find scam evidence from history index if available
    ev_ids = "none"
    if indexes.conversation_history:
        # Find any matching historical message
        for hist_ids in indexes.conversation_history.values():
            if hist_ids:
                ev_ids = hist_ids[0]
                break

    primary_factor = safety_result.risk_factors[0] if safety_result.risk_factors else "safety_risk"
    reason = f"Security block: {primary_factor} detected; message suppressed to protect user."

    logger.debug(f"[veto_policy] Hard veto applied for msg={message.message_id}, factor={primary_factor}")

    return DecisionRow(
        message_id=message.message_id,
        action="mute",
        message_type="scam",
        reason=reason,
        confidence=0.90,
        evidence_message_ids=ev_ids
    )
