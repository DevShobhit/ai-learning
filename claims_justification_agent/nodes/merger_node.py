import logging
from typing import Any, Dict, List

from llm import get_text_llm
from models import (
    ClaimState,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    MergerResult,
    ImageAnalysis,
    SubClaim,
)
from prompts import MERGER_PROMPT

logger = logging.getLogger(__name__)


def _format_sub_claims(sub_claims: List[SubClaim]) -> str:
    lines = []
    for i, sc in enumerate(sub_claims):
        lines.append(
            f"  {i+1}. issue_type={sc.issue_type}, object_part={sc.object_part}")
    return "\n".join(lines)


def _format_single_analysis(a: ImageAnalysis) -> List[str]:
    """Format one image analysis into readable lines."""
    lines = [
        f"  Image {a.image_id}:",
        f"    object_present={a.object_present}, part_visible={a.object_part_visible}",
        f"    object_match={a.object_match}",
        f"    issue_reported (from claim)={a.issue_reported}, issue_detected (from VLM)={a.issue_detected}",
        f"    damage_visible={a.damage_visible}, confidence={a.confidence}",
        f"    quality_flags={a.quality_flags}, auth_flags={a.authenticity_flags}",
        f"    text_instruction={a.has_text_instruction}",
        f"    DESCRIPTION (compare across images): {a.description}",
    ]
    if a.distinguishable_features:
        lines.append(f"    DISTINGUISHING FEATURES: {a.distinguishable_features}")
    if a.key_identification_feature:
        lines.append(f"    KEY IDENTIFICATION FEATURE: {a.key_identification_feature}")
    if "[FALLBACK from raw text]" in a.description:
        lines.append(f"    ⚠ NOTE: This analysis was extracted via fallback because JSON parsing failed.")
    return lines


def _format_cross_image_comparison(analyses: List[ImageAnalysis]) -> List[str]:
    """Format a cross-image comparison section."""
    lines = [f"\n  --- CROSS-IMAGE COMPARISON ---"]
    lines.append(f"  Number of images: {len(analyses)}")

    objects = set(a.object_present for a in analyses if a.object_present not in ("unknown", "none"))
    lines.append(f"  Objects detected: {', '.join(sorted(objects)) if objects else 'mixed/unknown'}")

    parts = set(a.object_part_visible for a in analyses if a.object_part_visible != "unknown")
    lines.append(f"  Parts visible: {', '.join(sorted(parts)) if parts else 'mixed/unknown'}")

    reported = set(a.issue_reported for a in analyses if a.issue_reported)
    detected = set(a.issue_detected for a in analyses if a.issue_detected not in ("unknown", "none"))
    lines.append(f"  Claimed issue: {', '.join(sorted(reported)) if reported else 'unknown'}")
    lines.append(f"  Detected issue(s): {', '.join(sorted(detected)) if detected else 'none'}")

    key_feats = [(a.image_id, a.key_identification_feature) for a in analyses if a.key_identification_feature]
    if key_feats:
        lines.append(f"  KEY FEATURES (check if all refer to the SAME object):")
        for img_id, feat in key_feats:
            lines.append(f"    [{img_id}] {feat}")

    lines.append(f"  All descriptions together for comparison:")
    for a in analyses:
        lines.append(f"    [{a.image_id}] {a.description}")

    return lines


def _format_image_analyses(analyses: List[ImageAnalysis]) -> str:
    lines = []
    for a in analyses:
        lines.extend(_format_single_analysis(a))

    if len(analyses) >= 2:
        lines.extend(_format_cross_image_comparison(analyses))

    return "\n".join(lines)


def _format_raw_content(raw_content: Dict[str, str]) -> str:
    if not raw_content:
        return "None"
    lines = []
    for img_id, text in raw_content.items():
        lines.append(
            f"  Image {img_id} (raw VLM response — JSON parse failed):")
        lines.append(f"    {text[:300]}")
    return "\n".join(lines)


def _init_merger_llm(errors: list):
    """Initialize the LLM with structured output for merger.

    Returns (llm, None) on success or (None, error_dict) on failure.
    """
    try:
        llm = get_text_llm().with_structured_output(MergerResult)
        return llm, None
    except Exception as e:
        logger.error("merger: LLM init failed: %s", e)
        errors.append(ErrorInfo(
            node="merger",
            message=f"Failed to initialize LLM for merger: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.CONFIG_ERROR,
            exception_type=type(e).__name__,
        ))
        return None, {
            "merger_result": MergerResult(),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "merger",
        }


def _build_merger_inputs(state: ClaimState) -> Dict[str, str]:
    """Prepare the input dict for the merger prompt."""
    sub_claims = state.parsed_claim.sub_claims if state.parsed_claim else []
    image_analyses = state.image_analyses or []
    evidence_status = state.evidence_status
    user_history = state.user_history or {}
    batch = state.batch_result

    return {
        "claim_object": state.claim_object,
        "conversation": state.user_claim[:500],
        "sub_claims": _format_sub_claims(sub_claims),
        "image_analyses": _format_image_analyses(image_analyses),
        "evidence_status": str(evidence_status.model_dump()) if evidence_status else "{}",
        "user_history": str(user_history) if user_history else "none",
        "batch_summary": batch.summary if batch else "No batch summary available",
        "raw_parsed_content": _format_raw_content(state.raw_parsed_content or {}),
    }


def merger_node(state: ClaimState) -> Dict[str, Any]:
    """Combine all pipeline signals into a final verdict.

    Uses ChatNVIDIA with structured output bound to MergerResult schema.
    The model receives the parsed claim, image analyses (per-image VLM),
    batch summary, evidence status, and user history, then returns a
    validated MergerResult directly.

    Error handling:
    - LLM init failure → CRITICAL, stop pipeline
    - LLM invocation failure → CRITICAL, stop pipeline
    """
    logger.info("merger: fusing signals for %s", state.user_id)
    errors = state.errors.copy()

    llm, init_error = _init_merger_llm(errors)
    if init_error is not None:
        return init_error

    try:
        chain = MERGER_PROMPT | llm
        result = chain.invoke(_build_merger_inputs(state))
        logger.info("merger: status=%s issue=%s part=%s",
                    result.primary_claim_status.value,
                    result.primary_issue_type,
                    result.primary_object_part)
        return {"merger_result": result, "errors": errors}
    except Exception as e:
        logger.error("merger: LLM call failed: %s", e)
        errors.append(ErrorInfo(
            node="merger",
            message=f"Merger LLM call failed: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.API_ERROR,
            exception_type=type(e).__name__,
        ))
        return {
            "merger_result": MergerResult(),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "merger",
        }
