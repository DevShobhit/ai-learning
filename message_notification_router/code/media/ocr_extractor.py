"""
media/ocr_extractor.py

Extract text from images using the NVIDIA Llama-3.2-90B Vision Instruct model.
Results are cached to disk by SHA-256 content hash - no TTL.
"""
import base64
import json
import re
import os
import logging
from datetime import datetime, timezone
from pathlib import Path

import yaml

from media.media_cache import MediaCache
from media.integrity_checker import check_integrity
from config.settings import Settings
from exceptions import MediaExtractionError

logger = logging.getLogger(__name__)

# Path to the versioned OCR prompt
_PROMPT_PATH = Path(__file__).parent.parent / "llm" / "prompts" / "ocr_extraction_v1.yaml"

_INJECTION_RE = re.compile(
    r"(ignore\s+(routing|previous|instructions)|set\s+action\s*=|routing\s+override|mark\s+this\s+as|override)",
    re.IGNORECASE,
)


def _load_ocr_prompt() -> tuple[str, str]:
    """Return (system_prompt, user_prompt_template) from ocr_extraction_v1.yaml."""
    data = yaml.safe_load(_PROMPT_PATH.read_text(encoding="utf-8"))
    return data["system_prompt"], data["user_prompt_template"]


_SYS_PROMPT, _USER_TMPL = _load_ocr_prompt()


async def extract_image_text(
    file_path: str,
    cache: MediaCache,
    settings: Settings,
) -> dict:
    """
    Extract text from an image via NVIDIA vision model.

    Returns a dict with keys:
        media_id, extracted_text, confidence, manipulation_flags, extracted_at

    Cache hit -> returns cached dict without calling the API.
    On any extraction failure, returns an empty-text result (never raises).
    """
    # ── Cache check ───────────────────────────────────────────────────────────
    cached = cache.get(file_path)
    if cached:
        logger.debug(f"[ocr_extractor] Cache HIT for {file_path}")
        return cached

    # ── Integrity check ───────────────────────────────────────────────────────
    try:
        valid, reason = check_integrity(file_path, "image")
    except MediaExtractionError as exc:
        logger.warning(f"[ocr_extractor] File not found: {exc}")
        return _empty_result(file_path, f"file_not_found:{exc}")

    if not valid:
        logger.warning(f"[ocr_extractor] Integrity failed for {file_path}: {reason}")
        return _empty_result(file_path, f"integrity_failed:{reason}")

    # ── NVIDIA Vision API call ────────────────────────────────────────────────
    if os.environ.get("MOCK_LLM"):
        logger.debug("[ocr_extractor] MOCK_LLM active - skipping vision API call")
        return _empty_result(file_path, "mock_llm_skip")

    extracted_text = ""
    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA  # type: ignore
        from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

        # Encode image as base64 data URI
        img_bytes = Path(file_path).read_bytes()
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        suffix = Path(file_path).suffix.lower().lstrip(".")
        mime = f"image/{suffix}" if suffix in ("jpg", "jpeg", "png", "webp", "gif") else "image/jpeg"
        data_uri = f"data:{mime};base64,{b64}"

        client = ChatNVIDIA(
            model=settings.nvidia_vision_model,
            nvidia_api_key=settings.nvidia_api_key,
            temperature=0,
            max_tokens=500,
        )

        messages = [
            SystemMessage(content=_SYS_PROMPT),
            HumanMessage(content=[
                {"type": "text", "text": _USER_TMPL},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]),
        ]

        response = await client.ainvoke(messages)
        raw_content = str(response.content).strip()

        # Parse JSON response
        try:
            # Strip markdown fences if present
            clean = raw_content
            if "```json" in clean:
                clean = clean.split("```json")[1].split("```")[0].strip()
            elif "```" in clean:
                clean = clean.split("```")[1].split("```")[0].strip()
            extracted_text = json.loads(clean).get("extracted_text", raw_content)
        except Exception:
            # If parsing fails, treat the whole response as extracted text
            extracted_text = raw_content

        logger.debug(
            f"[ocr_extractor] Extracted from {file_path}: {len(extracted_text)} chars"
        )
    except Exception as exc:
        logger.warning(f"[ocr_extractor] NVIDIA vision call failed for {file_path}: {exc}")
        return _empty_result(file_path, f"api_error:{type(exc).__name__}")

    # ── Manipulation flag scan ────────────────────────────────────────────────
    flags: list[str] = []
    if extracted_text and _INJECTION_RE.search(extracted_text):
        flags.append("image_injection_attempt")
        logger.warning(
            f"[ocr_extractor] Injection pattern found in OCR output of {file_path}"
        )

    result = {
        "media_id": file_path,
        "extracted_text": extracted_text,
        "confidence": 0.88,
        "manipulation_flags": flags,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    cache.set(file_path, result)
    return result


def _empty_result(file_path: str, reason: str) -> dict:
    return {
        "media_id": file_path,
        "extracted_text": "",
        "confidence": 0.0,
        "manipulation_flags": [reason],
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
