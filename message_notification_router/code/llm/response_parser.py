import json
import logging
from graph.state import LLMDecision

logger = logging.getLogger(__name__)

def parse_and_enforce(raw_response: str) -> LLMDecision:
    try:
        # Extract JSON block if surrounded by markdown code fences
        cleaned = raw_response.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()

        data = json.loads(cleaned)

        action = data.get("action", "digest")
        msg_type = data.get("message_type", "unknown")
        reason = data.get("reason", "Parsed LLM routing decision.")
        confidence = float(data.get("confidence", 0.80))
        ev_ids = data.get("evidence_message_ids", [])

        # Enforce consistency: scam/spam must be mute
        if msg_type == "scam":
            action = "mute"
        elif msg_type == "spam":
            action = "mute"

        # Truncate evidence IDs to max 3
        if len(ev_ids) > 3:
            ev_ids = ev_ids[:3]

        return LLMDecision(
            action=action,
            message_type=msg_type,
            reason=reason,
            confidence=max(0.75, min(0.92, confidence)),
            evidence_message_ids=ev_ids
        )
    except Exception as e:
        logger.warning(f"[response_parser] Failed to parse LLM response: {e}. Falling back to default.")
        return LLMDecision(
            action="digest",
            message_type="unknown",
            reason="Fallback routing due to LLM parsing error.",
            confidence=0.75,
            evidence_message_ids=[]
        )
