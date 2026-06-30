import logging
from typing import Any, Dict

from models import ClaimState, ErrorSeverity, OutputRow

logger = logging.getLogger(__name__)


def error_handler_node(state: ClaimState) -> Dict[str, Any]:
    """Handle blocking errors: fill safe defaults and stop pipeline.

    Triggered when any earlier node sets has_blocking_error=True.
    Produces an OutputRow with safe fallback values reflecting the
    error state, including manual_review_required in risk_flags so
    a human reviewer can investigate.
    """
    logger.warning("error_handler: pipeline stopped at %s",
                   state.pipeline_stopped_at)
    errors = state.errors[:]
    error_summary = "; ".join(
        f"[{e.severity}] {e.node}: {e.message[:80]}"
        for e in errors
        if e.severity != ErrorSeverity.WARNING
    ) or "Unknown error"

    output = OutputRow(
        user_id=state.user_id,
        image_paths=state.raw_image_paths,
        user_claim=state.user_claim,
        claim_object=state.claim_object,
        evidence_standard_met="false",
        evidence_standard_met_reason=f"Pipeline stopped at {state.pipeline_stopped_at or 'unknown'}",
        risk_flags="manual_review_required",
        issue_type="unknown",
        object_part="unknown",
        claim_status="not_enough_information",
        claim_status_justification=f"Pipeline error: {error_summary}",
        supporting_image_ids="none",
        valid_image="false",
        severity="unknown",
    )

    return {"output_row": output, "errors": errors}
