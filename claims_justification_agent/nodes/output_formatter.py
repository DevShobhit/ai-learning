import logging
from typing import Any, Dict, List

from models import ClaimState, ErrorCategory, ErrorInfo, ErrorSeverity, OutputRow

logger = logging.getLogger(__name__)


def _format_risk_flags(flags: List[str]) -> str:
    if not flags:
        return "none"
    filtered = [f for f in flags if f and f != "none"]
    return ";".join(filtered) if filtered else "none"


def _format_supporting_ids(ids: List[str]) -> str:
    if not ids:
        return "none"
    return ";".join(ids)


def format_output_node(state: ClaimState) -> Dict[str, Any]:
    """Assemble the final CSV output row from pipeline results.

    This is a deterministic node that maps structured Pydantic results
    into the flat string-typed schema required by output.csv. No LLM
    call — pure data transformation with safe fallbacks for None values.
    """
    logger.info("format_output: assembling output for %s", state.user_id)
    errors = state.errors.copy()

    try:
        merger = state.merger_result
        risk = state.risk_result

        claim_status = merger.primary_claim_status.value if merger else "not_enough_information"
        issue_type = merger.primary_issue_type if merger else "unknown"
        object_part = merger.primary_object_part if merger else "unknown"
        justification = merger.primary_justification if merger else ""
        supporting_ids = merger.primary_supporting_image_ids if merger else []
        evidence_met = merger.evidence_standard_met if merger else False
        evidence_reason = merger.evidence_standard_met_reason if merger else ""
        valid_image = merger.valid_image if merger else True
        risk_flags = risk.risk_flags if risk else []
        severity = risk.severity.value if risk else "unknown"

        output = OutputRow(
            user_id=state.user_id,
            image_paths=state.raw_image_paths,
            user_claim=state.user_claim,
            claim_object=state.claim_object,
            evidence_standard_met=str(evidence_met).lower(),
            evidence_standard_met_reason=evidence_reason,
            risk_flags=_format_risk_flags(risk_flags),
            issue_type=issue_type,
            object_part=object_part,
            claim_status=claim_status,
            claim_status_justification=justification,
            supporting_image_ids=_format_supporting_ids(supporting_ids),
            valid_image=str(valid_image).lower(),
            severity=severity,
        )

        logger.info("format_output: status=%s issue=%s part=%s severity=%s",
                    output.claim_status, output.issue_type, output.object_part, output.severity)
        return {"output_row": output, "errors": errors}
    except Exception as e:
        logger.error("format_output: assembly failed: %s", e)
        errors.append(ErrorInfo(
            node="format_output",
            message=f"Output formatting failed: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.INTERNAL_ERROR,
            exception_type=type(e).__name__,
        ))
        return {
            "output_row": None,
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "format_output",
        }
