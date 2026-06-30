import json
import logging
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser

import config
from cache import ImageAnalysisCache
from llm import get_vision_llm
from models import (
    ClaimState,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    ImageAnalysis,
    VLMOutput,
)
from prompts import IMAGE_ANALYZER_SYSTEM, IMAGE_ANALYZER_USER
from utils.io import encode_image, extract_image_id
from utils.vlm import parse_or_fallback

_VLM_PARSER = PydanticOutputParser(pydantic_object=VLMOutput)
_FORMAT_INSTRUCTIONS = _VLM_PARSER.get_format_instructions()

logger = logging.getLogger(__name__)
_cache: ImageAnalysisCache = ImageAnalysisCache()


def _default_analysis(image_id: str) -> ImageAnalysis:
    return ImageAnalysis(image_id=image_id, description="Image could not be analyzed.")


def _handle_image_load(img_path: str, img_id: str) -> Tuple[Optional[str], Optional[ErrorInfo]]:
    """Try to encode an image file to base64. Returns (b64, error_or_none)."""
    try:
        b64 = encode_image(img_path)
    except Exception as e:
        error = ErrorInfo(
            node="analyze_images",
            message=f"Failed to load image {img_path}: {e}",
            severity=ErrorSeverity.WARNING,
            category=ErrorCategory.IMAGE_LOAD_ERROR,
            exception_type=type(e).__name__,
        )
        return None, error

    if b64 is None:
        error = ErrorInfo(
            node="analyze_images",
            message=f"Image file not found or unreadable: {img_path}",
            severity=ErrorSeverity.WARNING,
            category=ErrorCategory.IMAGE_LOAD_ERROR,
        )
        return None, error

    return b64, None


def _extract_claimed_parts(state: ClaimState) -> Tuple[str, str]:
    """Extract semicolon-joined claimed issues and parts from parsed sub-claims."""
    sub_claims = state.parsed_claim.sub_claims if state.parsed_claim else []
    claimed_issues = ";".join(sc.issue_type for sc in sub_claims) or "unknown"
    claimed_parts = ";".join(sc.object_part for sc in sub_claims) or "unknown"
    return claimed_issues, claimed_parts


def _build_vlm_messages(
    img_id: str,
    b64: str,
    claim_object: str,
    claimed_issues: str,
    claimed_parts: str,
) -> list:
    """Build the system + human message list for the VLM call."""
    user_text = IMAGE_ANALYZER_USER.format(
        claim_object=claim_object,
        claimed_issues=claimed_issues,
        claimed_parts=claimed_parts,
        image_names=img_id,
    )
    user_text_with_format = user_text + "\n\n" + _FORMAT_INSTRUCTIONS
    content: List[dict] = [
        {"type": "text", "text": user_text_with_format},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
        },
    ]
    return [
        SystemMessage(content=IMAGE_ANALYZER_SYSTEM),
        HumanMessage(content=content),
    ]


def _try_structured_output(
    messages: list,
    img_id: str,
    claimed_issue: str,
) -> Optional[ImageAnalysis]:
    """Tier 1: Try API-level structured output (json_mode)."""
    try:
        vision_llm = get_vision_llm()
        logger.info("  calling VLM for %s ...", img_id)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*not known to support structured output")
            structured_llm = vision_llm.with_structured_output(VLMOutput, method="json_mode")

        vlm_result = structured_llm.invoke(messages)
        if vlm_result is None:
            raise ValueError("structured output returned None")
        return ImageAnalysis(
            **vlm_result.model_dump(),
            issue_reported=claimed_issue,
            detailed_review=vlm_result.model_dump_json(),
        )
    except Exception as e:
        logger.info("  structured output failed for %s: %s", img_id, e)
        return None


def _try_pydantic_parser(
    messages: list,
    img_id: str,
    claimed_issue: str,
) -> Tuple[Optional[ImageAnalysis], Optional[str]]:
    """Tier 2: Try PydanticOutputParser from raw text response."""
    try:
        vision_llm = get_vision_llm()
        response = vision_llm.invoke(messages)
        raw = response.content
        parsed = _VLM_PARSER.parse(raw)
        analysis = ImageAnalysis(
            **parsed.model_dump(),
            issue_reported=claimed_issue,
            detailed_review=raw,
        )
        return analysis, None
    except Exception as e:
        logger.info("  PydanticOutputParser failed for %s: %s", img_id, e)
        return None, None


def _call_vlm_with_fallback(
    messages: list,
    img_id: str,
    claimed_issue: str,
    errors: List[ErrorInfo],
) -> Tuple[Optional[ImageAnalysis], Optional[str]]:
    """Run VLM with 3-tier fallback: structured → parser → keyword extraction.

    Returns (analysis, raw_fallback_text_or_none).
    """
    # Tier 1: Structured output
    analysis = _try_structured_output(messages, img_id, claimed_issue)
    if analysis is not None:
        return analysis, None

    # Tier 2: PydanticOutputParser
    analysis, raw = _try_pydantic_parser(messages, img_id, claimed_issue)
    if analysis is not None:
        return analysis, raw

    # Tier 3: Keyword fallback
    logger.info("  falling back to keyword extraction for %s", img_id)
    raw_text = raw or ""
    analysis, raw_fallback = parse_or_fallback(raw_text, img_id, errors, claimed_issue)
    return analysis, raw_fallback


def analyze_images_node(state: ClaimState) -> Dict[str, Any]:
    logger.info("analyze_images: %d image(s) to process", len(state.image_paths))
    errors = state.errors.copy()
    analyses: List[ImageAnalysis] = []
    raw_content: Dict[str, str] = state.raw_parsed_content.copy()
    load_failures = 0

    for img_idx, img_path in enumerate(state.image_paths):
        img_id = extract_image_id(img_path)

        if img_idx > 0 and config.VLM_DELAY > 0:
            logger.info("  rate-limit delay %.1fs ...", config.VLM_DELAY)
            time.sleep(config.VLM_DELAY)

        b64, load_error = _handle_image_load(img_path, img_id)
        if load_error is not None:
            load_failures += 1
            errors.append(load_error)
            analyses.append(_default_analysis(img_id))
            continue

        claimed_issues, claimed_parts = _extract_claimed_parts(state)

        if config.CACHE_ENABLED:
            cached = _cache.get_single(
                img_path, state.claim_object, claimed_issues, claimed_parts
            )
            if cached is not None:
                logger.info("  cache HIT for %s", img_id)
                cached_raw = _cache.get_single_raw(
                    img_path, state.claim_object, claimed_issues, claimed_parts
                )
                if cached_raw is not None:
                    raw_content[img_id] = cached_raw
                analyses.append(cached)
                continue

        messages = _build_vlm_messages(
            img_id, b64, state.claim_object, claimed_issues, claimed_parts
        )
        claimed_issue = claimed_issues.split(";")[0] if claimed_issues else "unknown"

        try:
            analysis, raw_fallback = _call_vlm_with_fallback(
                messages, img_id, claimed_issue, errors
            )
        except Exception as e:
            errors.append(ErrorInfo(
                node="analyze_images",
                message=f"VLM API call failed for {img_id}: {e}",
                severity=ErrorSeverity.CRITICAL,
                category=ErrorCategory.API_ERROR,
                exception_type=type(e).__name__,
            ))
            analysis = _default_analysis(img_id) if analysis is None else analysis
            return {
                "image_analyses": analyses + [analysis],
                "errors": errors,
                "raw_parsed_content": raw_content,
                "has_blocking_error": True,
                "pipeline_stopped_at": "analyze_images",
            }

        raw = ""
        if raw_fallback is not None:
            raw_content[img_id] = raw_fallback
            raw = raw_fallback

        if config.CACHE_ENABLED:
            _cache.put_single(
                img_path, state.claim_object, claimed_issues, claimed_parts,
                analysis, raw_response=raw,
            )

        analyses.append(analysis)
        logger.info(
            "  %s object=%s part=%s damage=%s confidence=%s",
            img_id,
            analysis.object_present,
            analysis.object_part_visible,
            analysis.damage_visible,
            analysis.confidence,
        )

    if load_failures == len(state.image_paths) and not analyses:
        errors.append(ErrorInfo(
            node="analyze_images",
            message="No valid images could be loaded for analysis",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.IMAGE_MISSING,
        ))
        return {
            "image_analyses": [],
            "errors": errors,
            "raw_parsed_content": raw_content,
            "has_blocking_error": True,
            "pipeline_stopped_at": "analyze_images",
        }

    logger.info("analyze_images: %d/%d images analyzed", len(analyses), len(state.image_paths))
    return {
        "image_analyses": analyses,
        "errors": errors,
        "raw_parsed_content": raw_content,
    }
