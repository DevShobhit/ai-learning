import logging
from typing import Any, Dict, List, Set

from models import BatchResult, ClaimState, ImageAnalysis

logger = logging.getLogger(__name__)

_CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1, "unknown": 0}


def _ranked_confidence(confidence: str) -> int:
    return _CONFIDENCE_RANK.get(confidence, 0)


def _find_supporting_ids(analyses: List[ImageAnalysis], all_ids: List[str]) -> List[str]:
    """Pick supporting images: damage-visible + medium confidence, else high confidence, else first."""
    supporting_ids = [
        a.image_id for a in analyses
        if a.damage_visible and _ranked_confidence(a.confidence) >= _ranked_confidence("medium")
    ]
    if not supporting_ids:
        supporting_ids = [a.image_id for a in analyses if a.confidence == "high"]
    if not supporting_ids:
        supporting_ids = all_ids[:1]
    return supporting_ids


def _aggregate_analyses(
    analyses: List[ImageAnalysis],
) -> Dict[str, Any]:
    """Iterate analyses once, collecting all aggregate metrics."""
    all_ids: List[str] = []
    quality_concerns: Set[str] = set()
    authenticity_concerns: Set[str] = set()
    assessable_count = 0
    damage_count = 0
    has_text_instruction = False
    best_confidence = "low"

    for a in analyses:
        all_ids.append(a.image_id)
        conf_rank = _ranked_confidence(a.confidence)
        if conf_rank >= _ranked_confidence(best_confidence):
            best_confidence = a.confidence

        if conf_rank >= _ranked_confidence("medium") and a.object_match is not False and a.object_part_visible != "unknown":
            assessable_count += 1

        if a.damage_visible:
            damage_count += 1

        if a.quality_flags:
            quality_concerns.update(a.quality_flags)

        if a.authenticity_flags:
            authenticity_concerns.update(a.authenticity_flags)

        if a.has_text_instruction:
            has_text_instruction = True

    return {
        "all_ids": all_ids,
        "assessable_count": assessable_count,
        "damage_count": damage_count,
        "best_confidence": best_confidence,
        "quality_concerns": quality_concerns,
        "authenticity_concerns": authenticity_concerns,
        "has_text_instruction": has_text_instruction,
    }


def _build_summary_parts(
    image_count: int,
    assessable_count: int,
    damage_count: int,
    best_confidence: str,
    quality_concerns: Set[str],
    authenticity_concerns: Set[str],
) -> str:
    """Build a human-readable summary string from aggregate metrics."""
    parts: List[str] = []

    if assessable_count > 0:
        parts.append(f"{assessable_count}/{image_count} image(s) assessable")

    if damage_count > 0:
        parts.append(f"damage detected in {damage_count} image(s)")
    else:
        parts.append("no damage detected")

    parts.append(f"confidence={best_confidence}")

    if quality_concerns:
        parts.append(f"quality: {', '.join(sorted(quality_concerns))}")

    if authenticity_concerns:
        parts.append(f"authenticity: {', '.join(sorted(authenticity_concerns))}")

    return "; ".join(parts)


def image_results_merger_node(state: ClaimState) -> Dict[str, Any]:
    """Deterministically aggregate per-image analyses into a Merged Result.

    This node replaces the old batched-VLM call. Since each image is now
    analyzed independently (1 image per VLM call), this node collects the
    individual ImageAnalysis objects and produces a unified summary:

    - Counts assessable images (high/medium confidence, object matched)
    - Counts images with damage detected
    - Picks best supporting images (highest confidence, damage visible)
    - Merges quality/authenticity flags
    - Produces a short summary text for downstream nodes

    This is purely rule-based — no LLM call, deterministic.
    """
    logger.info("batch_images: aggregating %d image analysis(es)",
                len(state.image_analyses or []))
    errors = state.errors.copy()
    analyses = state.image_analyses or []

    if not analyses:
        result = BatchResult(
            image_count=0,
            summary="No image analyses available.",
            batch_success=False,
        )
        return {"batch_result": result, "errors": errors}

    agg = _aggregate_analyses(analyses)
    supporting_ids = _find_supporting_ids(analyses, agg["all_ids"])
    summary = _build_summary_parts(
        image_count=len(analyses),
        assessable_count=agg["assessable_count"],
        damage_count=agg["damage_count"],
        best_confidence=agg["best_confidence"],
        quality_concerns=agg["quality_concerns"],
        authenticity_concerns=agg["authenticity_concerns"],
    )

    result = BatchResult(
        image_count=len(analyses),
        assessable_count=agg["assessable_count"],
        damage_detected_count=agg["damage_count"],
        aggregate_confidence=agg["best_confidence"],
        all_image_ids=agg["all_ids"],
        supporting_image_ids=supporting_ids,
        quality_concerns=sorted(agg["quality_concerns"]),
        authenticity_concerns=sorted(agg["authenticity_concerns"]),
        has_text_instruction=agg["has_text_instruction"],
        summary=summary,
        batch_success=agg["assessable_count"] > 0,
    )

    logger.info("batch_images: %s", result.summary)
    return {"batch_result": result, "errors": errors}
