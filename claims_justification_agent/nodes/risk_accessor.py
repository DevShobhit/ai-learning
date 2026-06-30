import json
import logging
from typing import Any, Dict, List

from llm import get_text_llm
from models import (
    ClaimState,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    ImageAnalysis,
    RiskResult,
)
from prompts import RISK_PROMPT

logger = logging.getLogger(__name__)


def _build_key_features_summary(image_analyses: List[ImageAnalysis]) -> str:
    """Format key identification features from image analyses for the prompt."""
    if not image_analyses:
        return "None"
    items = []
    for a in image_analyses:
        feat = a.key_identification_feature or "not provided"
        items.append(f"  [{a.image_id}] {feat}")
    return "\n" + "\n".join(items)


def _init_risk_llm(errors: list):
    """Initialize the LLM with structured output for risk assessment.

    Returns (llm, None) on success or (None, error_dict) on failure.
    """
    try:
        llm = get_text_llm().with_structured_output(RiskResult)
        return llm, None
    except Exception as e:
        logger.error("risk: LLM init failed: %s", e)
        errors.append(ErrorInfo(
            node="risk",
            message=f"Failed to initialize LLM for risk assessment: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.CONFIG_ERROR,
            exception_type=type(e).__name__,
        ))
        return None, {
            "risk_result": RiskResult(),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "risk",
        }


def risk_accessor_node(state: ClaimState) -> Dict[str, Any]:
    """Assess risk flags and severity from the fused decision and image analyses.

    Uses ChatNVIDIA with structured output bound to RiskResult schema.
    Rules enforced via prompt: additive flags only, NEI → unknown severity,
    contradicted + no damage → none severity.

    Error handling:
    - LLM init failure → CRITICAL, stop pipeline
    - LLM invocation failure → CRITICAL, stop pipeline
    """
    logger.info("risk: assessing risk for %s", state.user_id)
    errors = state.errors.copy()
    merger_result = state.merger_result
    image_analyses = state.image_analyses or []
    user_history = state.user_history or {}

    claimed_issue = merger_result.primary_issue_type if merger_result else "unknown"
    claimed_part = merger_result.primary_object_part if merger_result else "unknown"

    llm, init_error = _init_risk_llm(errors)
    if init_error is not None:
        return init_error

    key_features_summary = _build_key_features_summary(image_analyses)

    try:
        chain = RISK_PROMPT | llm
        result = chain.invoke({
            "merger_result": str(merger_result.model_dump()) if merger_result else "{}",
            "image_analyses": json.dumps(
                [a.model_dump() for a in image_analyses], indent=2
            ),
            "user_history": str(user_history) if user_history else "none",
            "claim_object": state.claim_object,
            "claimed_issue": claimed_issue,
            "claimed_part": claimed_part,
            "key_features_summary": key_features_summary,
        })
        logger.info("risk: severity=%s flags=%s manual_review=%s",
                    result.severity.value, result.risk_flags, result.manual_review_needed)
        return {"risk_result": result, "errors": errors}
    except Exception as e:
        logger.error("risk: LLM call failed: %s", e)
        errors.append(ErrorInfo(
            node="risk",
            message=f"Risk assessment LLM call failed: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.API_ERROR,
            exception_type=type(e).__name__,
        ))
        return {
            "risk_result": RiskResult(),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "risk",
        }
