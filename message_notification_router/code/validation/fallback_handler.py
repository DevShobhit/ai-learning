import logging
from graph.state import DecisionRow, NormalizedMessage

logger = logging.getLogger(__name__)

def produce_fallback(
    message: NormalizedMessage,
    failed_row: DecisionRow | None,
    violations: list[str]
) -> DecisionRow:
    logger.warning(f"[fallback_handler] Generating fallback for msg={message.message_id}. Violations: {violations}")

    action = "digest"
    msg_type = "unknown"
    if failed_row:
        if failed_row.action in ("notify", "digest", "mute"):
            action = failed_row.action
        if failed_row.message_type != "scam":
            msg_type = failed_row.message_type

    if msg_type == "scam":
        action = "mute"

    reason = "Fallback decision generated due to pipeline invariant violation."

    return DecisionRow(
        message_id=message.message_id,
        action=action,
        message_type=msg_type,
        reason=reason,
        confidence=0.75,
        evidence_message_ids="none"
    )
