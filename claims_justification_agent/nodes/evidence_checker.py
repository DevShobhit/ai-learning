import logging
from typing import Any, Dict, List, Optional, Tuple, Set

from models import ClaimState, ErrorCategory, ErrorInfo, ErrorSeverity, EvidenceStatus, ImageAnalysis
from utils.evidence import (
    available_families_for_object,
    check_cross_image_consistency,
    evaluate_against_requirement,
)

logger = logging.getLogger(__name__)

ISSUE_TYPE_FAMILIES = {
    "dent": "dent or scratch",
    "scratch": "dent or scratch",
    "crack": "crack, broken, or missing part",
    "glass_shatter": "crack, broken, or missing part",
    "broken_part": "crack, broken, or missing part",
    "missing_part": "crack, broken, or missing part",
    "torn_packaging": "crushed, torn, or seal damage",
    "crushed_packaging": "crushed, torn, or seal damage",
    "water_damage": "water, stain, or label damage",
    "stain": "water, stain, or label damage",
    "none": "general claim review",
    "unknown": "general claim review",
}


def find_requirement_by_family(
    requirements: List[Dict[str, str]],
    claim_object: str,
    issue_family: str,
) -> Optional[Dict[str, str]]:
    for req in requirements:
        req_obj = req.get("claim_object", "").strip().lower()
        req_applies = req.get("applies_to", "").strip().lower()
        if req_obj == claim_object and req_applies == issue_family:
            return req
    for req in requirements:
        req_obj = req.get("claim_object", "").strip().lower()
        req_applies = req.get("applies_to", "").strip().lower()
        if req_obj == "all" and req_applies == issue_family:
            return req
    for req in requirements:
        req_obj = req.get("claim_object", "").strip().lower()
        req_applies = req.get("applies_to", "").strip().lower()
        if req_obj == "all" and req_applies == "reviewability":
            return req
    return None


def _validate_evidence_inputs(
    state: ClaimState,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """Validate preconditions before evidence checking.

    Returns None if valid, or (return_dict, reason) if we should bail early.
    """
    if not state.parsed_claim or not state.parsed_claim.sub_claims:
        logger.warning("check_evidence: no parsed claim available")
        return ({"evidence_status": EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason="No claim could be parsed.",
        ), "errors": state.errors.copy()}, "no_parsed_claim")

    if state.parsed_claim.sub_claims[0].issue_type == "unknown":
        logger.warning("check_evidence: issue_type is unknown")
        return ({"evidence_status": EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason="Claim issue type is unknown; cannot determine evidence requirements.",
        ), "errors": state.errors.copy()}, "unknown_issue")

    if not state.image_analyses:
        logger.warning("check_evidence: no image analyses available")
        return ({"evidence_status": EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason="No images available to analyze.",
        ), "errors": state.errors.copy()}, "no_images")

    return None


def _validate_issue_for_object(
    issue_type: str,
    claim_object: str,
    errors: list,
) -> Optional[Dict[str, Any]]:
    """Check if the issue type is valid for the claim object.

    Returns None if valid, or error return dict if invalid.
    """
    available = available_families_for_object(claim_object)
    if available and issue_type not in available:
        logger.warning(
            "check_evidence: issue_type=%s not valid for object=%s; available=%s",
            issue_type, claim_object, available,
        )
        return {"evidence_status": EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason=(
                f"Issue '{issue_type}' is not a valid damage type for "
                f"'{claim_object}'. Available: {sorted(available)}."
            ),
        ), "errors": errors}
    return None


def _build_issue_summary(
    analyses: List[ImageAnalysis],
) -> Tuple[Set[str], Set[str]]:
    """Extract reported and detected issue sets from image analyses."""
    reported_issues = set(a.issue_reported for a in analyses if a.issue_reported)
    detected_issues = set(
        a.issue_detected for a in analyses
        if a.issue_detected not in ("unknown", "none")
    )
    return reported_issues, detected_issues


def _check_cross_image_consistency_with_issues(
    analyses: List[ImageAnalysis],
    matched_req: Optional[Dict],
) -> Optional[str]:
    """Check cross-image consistency and reported-vs-detected mismatch.

    Returns a reason string if inconsistency found, None otherwise.
    """
    cross_issue = check_cross_image_consistency(analyses)
    reported_issues, detected_issues = _build_issue_summary(analyses)

    if not cross_issue and reported_issues and detected_issues:
        reported = reported_issues.pop()
        if reported not in detected_issues and detected_issues:
            cross_issue = (
                f"Claim reports '{reported}' but images detect "
                f"'{', '.join(sorted(detected_issues))}'"
            )
    return cross_issue


def _build_requirement_text(matched_req: Optional[Dict]) -> str:
    """Build requirement reference text for reason strings."""
    if not matched_req:
        return ""
    req_text = matched_req.get("minimum_image_evidence", "")
    req_id = matched_req.get("requirement_id", "")
    if req_text:
        return f" Requirement ({req_id}): {req_text}"
    return ""


def _check_assessable_images(
    state: ClaimState,
    matched_req: Optional[Dict],
    object_part: str,
    errors: list,
) -> Optional[Dict[str, Any]]:
    """Find first image with high/medium confidence that can fully assess evidence.

    Returns None if no such image found, or evidence result dict.
    """
    for analysis in state.image_analyses:
        obj_match_ok = analysis.object_match is not False
        part_visible = analysis.object_part_visible != "unknown"
        damage_assessable = analysis.confidence in ("high", "medium")

        if obj_match_ok and part_visible and damage_assessable:
            ev_status = evaluate_against_requirement(matched_req, state.image_analyses)
            if not ev_status.evidence_standard_met:
                logger.info("check_evidence: evidence NOT MET — %s", ev_status.evidence_standard_met_reason)
                return {"evidence_status": EvidenceStatus(
                    evidence_standard_met=False,
                    evidence_standard_met_reason=ev_status.evidence_standard_met_reason,
                ), "errors": errors}

            logger.info("check_evidence: evidence MET via %s", analysis.image_id)
            reason = (
                f"Evidence met via {analysis.image_id}: {object_part} is visible "
                f"and can be assessed. {ev_status.evidence_standard_met_reason}"
            )
            return {"evidence_status": EvidenceStatus(
                evidence_standard_met=True,
                evidence_standard_met_reason=reason,
            ), "errors": errors}

    return None


def _check_low_quality_images(
    state: ClaimState,
    matched_req: Optional[Dict],
    errors: list,
) -> Optional[Dict[str, Any]]:
    """Find first image where the relevant part is visible (low quality).

    Returns None if no such image found, or evidence result dict.
    """
    for analysis in state.image_analyses:
        if analysis.object_part_visible != "unknown":
            logger.info("check_evidence: evidence MET (low quality) via %s", analysis.image_id)
            req_suffix = _build_requirement_text(matched_req)
            reason = (
                f"Evidence met via {analysis.image_id}: relevant area is visible, "
                f"though image quality may affect assessment.{req_suffix}"
            )
            return {"evidence_status": EvidenceStatus(
                evidence_standard_met=True,
                evidence_standard_met_reason=reason,
            ), "errors": errors}

    return None


def check_evidence_node(state: ClaimState) -> Dict[str, Any]:
    errors = state.errors.copy()

    try:
        requirements = state.evidence_requirements or []

        early_exit = _validate_evidence_inputs(state)
        if early_exit is not None:
            return early_exit[0]

        primary = state.parsed_claim.sub_claims[0]
        issue_type = primary.issue_type
        object_part = primary.object_part

        invalid_issue = _validate_issue_for_object(issue_type, state.claim_object, errors)
        if invalid_issue is not None:
            return invalid_issue

        issue_family = ISSUE_TYPE_FAMILIES.get(issue_type, "general claim review")
        matched_req = find_requirement_by_family(requirements, state.claim_object, issue_family)

        cross_issue = _check_cross_image_consistency_with_issues(state.image_analyses, matched_req)
        if cross_issue:
            logger.warning("check_evidence: cross-image inconsistency: %s", cross_issue)
            req_suffix = _build_requirement_text(matched_req)
            reason = f"Cross-image mismatch: {cross_issue}.{req_suffix}"
            return {"evidence_status": EvidenceStatus(
                evidence_standard_met=False,
                evidence_standard_met_reason=reason,
            ), "errors": errors}

        assessable_result = _check_assessable_images(state, matched_req, object_part, errors)
        if assessable_result is not None:
            return assessable_result

        low_quality_result = _check_low_quality_images(state, matched_req, errors)
        if low_quality_result is not None:
            return low_quality_result

        logger.info("check_evidence: evidence NOT MET — %s not clearly visible", object_part)
        req_suffix = _build_requirement_text(matched_req)
        reason = f"The claimed {object_part} is not clearly visible in the submitted image(s).{req_suffix}"
        return {"evidence_status": EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason=reason,
        ), "errors": errors}
    except Exception as e:
        logger.error("check_evidence: unexpected error: %s", e)
        errors.append(ErrorInfo(
            node="check_evidence",
            message=f"Evidence check failed unexpectedly: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.INTERNAL_ERROR,
            exception_type=type(e).__name__,
        ))
        return {
            "evidence_status": EvidenceStatus(
                evidence_standard_met=False,
                evidence_standard_met_reason="Internal error during evidence check.",
            ),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "check_evidence",
        }
