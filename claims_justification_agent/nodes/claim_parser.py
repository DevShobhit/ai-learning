import logging
from typing import Any, Dict

from llm import get_text_llm
from models import ClaimState, ErrorCategory, ErrorInfo, ErrorSeverity, ParsedClaim
from prompts import CLAIM_PARSER_PROMPT
from utils.io import ALLOWED_PARTS

logger = logging.getLogger(__name__)


def _init_parser_llm(errors: list):
    """Initialize the LLM with structured output for claim parsing.

    Returns (llm, None) on success or (None, error_dict) on failure.
    """
    try:
        llm = get_text_llm().with_structured_output(ParsedClaim)
        return llm, None
    except Exception as e:
        logger.error("parse_claim: LLM init failed: %s", e)
        errors.append(ErrorInfo(
            node="parse_claim",
            message=f"Failed to initialize LLM for claim parsing: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.CONFIG_ERROR,
            exception_type=type(e).__name__,
        ))
        return None, {
            "parsed_claim": ParsedClaim(),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "parse_claim",
        }


def parse_claim_node(state: ClaimState) -> Dict[str, Any]:
    """Extract structured sub-claims from the user conversation.

    Uses ChatNVIDIA with structured output bound to ParsedClaim schema.
    The LLM returns a validated Pydantic object directly — no manual
    JSON handling or fallback parsing needed.

    Error handling:
    - API/auth errors → CRITICAL, stop pipeline
    - Validation errors → ERROR, stop pipeline
    """
    logger.info("parse_claim: claim_object=%s", state.claim_object)
    errors = state.errors.copy()
    allowed_parts = ALLOWED_PARTS.get(state.claim_object, "unknown")

    llm, init_error = _init_parser_llm(errors)
    if init_error is not None:
        return init_error

    try:
        chain = CLAIM_PARSER_PROMPT | llm
        parsed = chain.invoke({
            "claim_object": state.claim_object,
            "allowed_parts": allowed_parts,
            "conversation": state.user_claim,
        })
        if not parsed or not parsed.sub_claims:
            logger.warning("parse_claim: LLM returned empty sub-claims")
            errors.append(ErrorInfo(
                node="parse_claim",
                message="LLM returned empty or invalid ParsedClaim",
                severity=ErrorSeverity.ERROR,
                category=ErrorCategory.PARSE_FAILURE,
            ))
            parsed = ParsedClaim()
            return {"parsed_claim": parsed, "errors": errors}

        sub = parsed.sub_claims[0]
        logger.info("parse_claim: issue=%s part=%s manipulation=%s",
                     sub.issue_type, sub.object_part, parsed.manipulation_attempt)
        return {"parsed_claim": parsed, "errors": errors}
    except Exception as e:
        logger.error("parse_claim: LLM call failed: %s", e)
        errors.append(ErrorInfo(
            node="parse_claim",
            message=f"Claim parsing LLM call failed: {e}",
            severity=ErrorSeverity.CRITICAL,
            category=ErrorCategory.API_ERROR,
            exception_type=type(e).__name__,
        ))
        return {
            "parsed_claim": ParsedClaim(),
            "errors": errors,
            "has_blocking_error": True,
            "pipeline_stopped_at": "parse_claim",
        }
