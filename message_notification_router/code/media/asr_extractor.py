"""
media/asr_extractor.py

Transcribe audio files using Groq's Whisper large-v3-turbo model.
Results are cached to disk by SHA-256 content hash - no TTL.
"""
import os
import re
import logging
from datetime import datetime, timezone
from pathlib import Path

from media.media_cache import MediaCache
from media.integrity_checker import check_integrity
from config.settings import Settings
from exceptions import MediaExtractionError

logger = logging.getLogger(__name__)

# Injection patterns to scan in the transcript (post-processing)
_INJECTION_RE = re.compile(
    r"(ignore\s+(routing|previous|instructions)|set\s+action\s*=|routing\s+override|mark\s+this\s+as|override)",
    re.IGNORECASE,
)


async def extract_audio(
    file_path: str,
    cache: MediaCache,
    settings: Settings,
) -> dict:
    """
    Transcribe an audio file via Groq Whisper.

    Returns a dict with keys:
        media_id, extracted_text, confidence, manipulation_flags, extracted_at

    Cache hit -> returns cached dict without calling the API.
    On any extraction failure, returns an empty-text result (never raises).
    """
    # ── Cache check ───────────────────────────────────────────────────────────
    cached = cache.get(file_path)
    if cached:
        logger.debug(f"[asr_extractor] Cache HIT for {file_path}")
        return cached

    # ── Integrity check ───────────────────────────────────────────────────────
    try:
        valid, reason = check_integrity(file_path, "voice")
    except MediaExtractionError as exc:
        logger.warning(f"[asr_extractor] File not found: {exc}")
        return _empty_result(file_path, f"file_not_found:{exc}")

    if not valid:
        logger.warning(f"[asr_extractor] Integrity failed for {file_path}: {reason}")
        return _empty_result(file_path, f"integrity_failed:{reason}")

    # ── Groq Whisper API call ─────────────────────────────────────────────────
    if os.environ.get("MOCK_LLM"):
        logger.debug("[asr_extractor] MOCK_LLM active - skipping Whisper API call")
        return _empty_result(file_path, "mock_llm_skip")

    extracted_text = ""
    try:
        from groq import Groq  # type: ignore

        client = Groq(api_key=settings.groq_api_key)
        audio_bytes = Path(file_path).read_bytes()

        # Groq expects a file-like tuple: (filename, bytes, content_type)
        transcription = client.audio.transcriptions.create(
            model=settings.groq_whisper_model,
            file=(Path(file_path).name, audio_bytes, "audio/mpeg"),
            response_format="text",
            temperature=0,
        )
        # response_format="text" returns a plain string, not an object
        extracted_text = str(transcription).strip() if transcription else ""
        logger.debug(
            f"[asr_extractor] Transcribed {file_path}: {len(extracted_text)} chars"
        )
    except Exception as exc:
        logger.warning(f"[asr_extractor] Groq Whisper failed for {file_path}: {exc}")
        return _empty_result(file_path, f"api_error:{type(exc).__name__}")

    # ── Manipulation flag scan ────────────────────────────────────────────────
    flags: list[str] = []
    if extracted_text and _INJECTION_RE.search(extracted_text):
        flags.append("audio_injection_attempt")
        logger.warning(
            f"[asr_extractor] Injection pattern found in transcript of {file_path}"
        )

    result = {
        "media_id": file_path,
        "extracted_text": extracted_text,
        "confidence": 0.90,  # Whisper doesn't return per-call confidence; use fixed value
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
