import json
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import ValidationError

import config
from models import ErrorCategory, ErrorInfo, ErrorSeverity, ImageAnalysis, VLMOutput

logger = logging.getLogger(__name__)


_KNOWN_PARTS = [
    "rear_bumper", "front_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "body",
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base",
    "box", "package_corner", "package_side", "seal", "label", "contents", "item",
]

_PART_ALIASES = {
    "back": "rear_bumper", "rear": "rear_bumper", "behind": "rear_bumper",
    "front": "front_bumper", "forward": "front_bumper", "face": "front_bumper",
    "side": "door", "door panel": "door",
    "display": "screen", "lcd": "screen", "monitor": "screen",
    "touchpad": "trackpad", "mouse": "trackpad",
    "carton": "box", "cardboard": "box",
    "edge": "package_corner",
    "side wall": "package_side", "wall": "package_side",
    "tape": "seal", "taped": "seal", "sticker": "seal",
    "tag": "label", "address": "label",
    "inside": "contents", "product": "contents",
    "object": "item",
}


def clean_vlm_text(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r'\*\*(.+?)\*\*', r'\1', cleaned)
    cleaned = re.sub(r'^\s*[\*\-]\s+', '', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'`{1,3}', '', cleaned)
    return cleaned.strip()


def extract_json(raw: str) -> Optional[str]:
    json_match = re.search(r'```(?:json)?\s*\n?({.*?})\n?\s*```', raw, re.DOTALL)
    if json_match:
        return json_match.group(1)
    brace_start = raw.find('{')
    if brace_start >= 0:
        depth = 0
        for i in range(brace_start, len(raw)):
            ch = raw[i]
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    candidate = raw[brace_start:i+1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        pass
    return None


def extract_kv_from_text(text: str) -> Dict[str, str]:
    result = {}
    patterns = [
        r'\*\s*\*\*(\w+)\*\*\s*:\s*(.+?)(?:\n|$)',
        r'\*\s*(\w+)\s*:\s*(.+?)(?:\n|$)',
        r'-\s*(\w+)\s*:\s*(.+?)(?:\n|$)',
        r'\"(\w+)\"\s*:\s*\"(.+?)\"',
        r'\"(\w+)\"\s*:\s*(true|false|null)',
        r'(\w+)\s*:\s*(.+?)(?:\n|$)',
    ]
    for pat in patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        for k, v in matches:
            k = k.strip().lower()
            v = v.strip().strip('",').strip()
            if k and v and k not in result:
                result[k] = v
    return result


def parse_vlm_field(field_name: str, value: Any, image_id: str) -> Any:
    if field_name in ("image_id",):
        return value if value and value != "null" else image_id
    if field_name in ("object_match", "issue_match"):
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        return str(value).lower() in ("true", "yes", "1")
    if field_name in ("damage_visible", "has_text_instruction"):
        if isinstance(value, bool):
            return value
        return str(value).lower() in ("true", "yes", "1")
    if field_name in ("quality_flags", "authenticity_flags", "supporting_image_ids", "distinguishable_features"):
        if isinstance(value, list):
            return value
        if isinstance(value, str) and value.strip().startswith("["):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                pass
        return []
    if field_name == "text_instruction_content":
        return value if value and value != "null" else None
    return value


# ---------------------------------------------------------------------------
# fallback_extract helpers
# ---------------------------------------------------------------------------

def _detect_object_present(text_lower: str) -> str:
    """Detect which known object is mentioned in the text."""
    for obj in ("car", "laptop", "package", "other", "none"):
        if re.search(rf'\b{obj}\b', text_lower):
            return obj
    return "unknown"


def _detect_damage_and_confidence(
    text_lower: str,
) -> Tuple[bool, bool, str, str]:
    """Detect no-damage flag, damage visibility, issue type, and confidence.

    Returns: (no_damage, damage_visible, issue_detected, confidence)
    """
    no_damage = bool(re.search(
        r'\b(no damage|undamaged|no visible|clean and intact|appears undamaged|'
        r'no scratches|no dents|no cracks|no issues|no signs of damage)\b', text_lower
    ))

    if no_damage:
        damage_visible = False
        issue_detected = "none"
    else:
        damage_visible = bool(re.search(
            r'\b(dent|scratch|crack|break|shatter|tear|crush|chip|stain|water damage|damage)\b', text_lower
        ))
        issue_detected = "unknown"

    confidence = "low"
    if re.search(r'\b(high confidence|certainly|clearly|definitely|very clear)\b', text_lower):
        confidence = "high"
    elif re.search(r'\b(medium confidence|likely|probably|appears|somewhat)\b', text_lower):
        confidence = "medium"

    return no_damage, damage_visible, issue_detected, confidence


def _detect_quality_flags(text_lower: str) -> List[str]:
    """Detect image quality issues from text."""
    flags = []
    for flag, pattern in [
        ("blurry_image", r'\b(blurr|unclear|fuzzy|out of focus)\b'),
        ("cropped_or_obstructed", r'\b(cropp?|obstruct|blocked|partial|cut off)\b'),
        ("low_light_or_glare", r'\b(low light|dark|glare|overexpos|underexpos|dim)\b'),
        ("wrong_angle", r'\b(wrong angle|bad angle|side view|unclear view|not clearly visible)\b'),
    ]:
        if re.search(pattern, text_lower):
            flags.append(flag)
    return flags


def _detect_issue_from_text(text_lower: str) -> Optional[str]:
    """Detect a specific issue type from text using known keywords."""
    for issue in ["dent", "scratch", "crack", "glass_shatter", "broken_part",
                   "missing_part", "torn_packaging", "crushed_packaging",
                   "water_damage", "stain"]:
        pattern = issue.replace("_", " ")
        if re.search(rf'\b{pattern}\b', text_lower):
            return issue
    return None


def _detect_object_part(text_lower: str) -> str:
    """Detect which object part is mentioned in the text."""
    for part in _KNOWN_PARTS:
        if part in text_lower:
            return part
    for alias, mapped in _PART_ALIASES.items():
        if alias in text_lower:
            return mapped
    return "unknown"


def fallback_extract(raw_text: str, image_id: str, claimed_issue: str = "") -> ImageAnalysis:
    text_lower = raw_text.lower()

    object_present = _detect_object_present(text_lower)
    no_damage, damage_visible, issue_detected, confidence = _detect_damage_and_confidence(text_lower)
    quality_flags = _detect_quality_flags(text_lower)

    if damage_visible and not no_damage:
        detected = _detect_issue_from_text(text_lower)
        if detected:
            issue_detected = detected

    object_part_visible = _detect_object_part(text_lower)

    kv = extract_kv_from_text(raw_text)
    if object_part_visible == "unknown" and "object_part_visible" in kv:
        object_part_visible = kv["object_part_visible"]
    if issue_detected in ("unknown", "none") and "issue_detected" in kv:
        issue_detected = kv["issue_detected"]
    if object_present == "unknown" and "object_present" in kv:
        object_present = kv["object_present"]

    desc = raw_text[:300].strip()
    return ImageAnalysis(
        image_id=image_id,
        object_present=object_present,
        object_part_visible=object_part_visible,
        issue_reported=claimed_issue,
        damage_visible=damage_visible,
        confidence=confidence,
        quality_flags=quality_flags,
        issue_detected=issue_detected,
        description=f"[FALLBACK from raw text] {desc}",
        detailed_review=raw_text,
    )


# ---------------------------------------------------------------------------
# parse_or_fallback helpers
# ---------------------------------------------------------------------------

def _try_parse_json_to_analysis(
    raw: str,
    image_id: str,
    claimed_issue: str,
    raw_for_cache: str,
) -> Optional[Tuple[ImageAnalysis, None]]:
    """Attempt to parse raw text as JSON and build an ImageAnalysis.

    Returns (analysis, None) on success, None on failure.
    """
    clean = clean_vlm_text(raw)
    json_str = extract_json(clean)
    if json_str is None:
        json_str = extract_json(raw)

    parsed = None
    if json_str:
        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                parsed = parsed[0] if parsed else {}
        except json.JSONDecodeError:
            json_str = None

    if parsed is None or json_str is None:
        return None

    try:
        parsed.setdefault("image_id", image_id)

        vlm_kwargs = {
            "image_id": parse_vlm_field("image_id", parsed.get("image_id", image_id), image_id),
            "object_present": parse_vlm_field("object_present", parsed.get("object_present", "unknown"), image_id),
            "object_part_visible": parse_vlm_field("object_part_visible", parsed.get("object_part_visible", "unknown"), image_id),
            "object_match": parse_vlm_field("object_match", parsed.get("object_match"), image_id),
            "issue_detected": parse_vlm_field("issue_detected", parsed.get("issue_detected", "unknown"), image_id),
            "issue_match": parse_vlm_field("issue_match", parsed.get("issue_match"), image_id),
            "damage_visible": parse_vlm_field("damage_visible", parsed.get("damage_visible", False), image_id),
            "confidence": parse_vlm_field("confidence", parsed.get("confidence", "low"), image_id),
            "quality_flags": parse_vlm_field("quality_flags", parsed.get("quality_flags", []), image_id),
            "authenticity_flags": parse_vlm_field("authenticity_flags", parsed.get("authenticity_flags", []), image_id),
            "has_text_instruction": parse_vlm_field("has_text_instruction", parsed.get("has_text_instruction", False), image_id),
            "text_instruction_content": parse_vlm_field("text_instruction_content", parsed.get("text_instruction_content"), image_id),
            "description": parse_vlm_field("description", parsed.get("description", ""), image_id),
            "distinguishable_features": parse_vlm_field("distinguishable_features", parsed.get("distinguishable_features", []), image_id),
            "key_identification_feature": parse_vlm_field("key_identification_feature", parsed.get("key_identification_feature", ""), image_id),
        }

        vlm = VLMOutput(**vlm_kwargs)

        analysis = ImageAnalysis(
            **vlm.model_dump(),
            issue_reported=claimed_issue,
            detailed_review=raw_for_cache,
        )
        return (analysis, None)
    except (json.JSONDecodeError, TypeError, ValueError, ValidationError) as e:
        logger.warning("VLM JSON extracted but parse/validate failed for %s: %s", image_id, e)
        return None


def parse_or_fallback(
    raw_response: str,
    image_id: str,
    errors: List[ErrorInfo],
    claimed_issue: str = "",
) -> Tuple[ImageAnalysis, Optional[str]]:
    raw = raw_response
    if isinstance(raw, list):
        raw = " ".join(str(item) for item in raw)
    if not isinstance(raw, str):
        raw = str(raw)

    raw_for_cache = raw

    result = _try_parse_json_to_analysis(raw, image_id, claimed_issue, raw_for_cache)
    if result is not None:
        return result

    logger.warning("VLM returned unparseable content for %s", image_id)
    if config.DEBUG_MODE:
        logger.debug("Raw VLM response for %s:\n%s", image_id, raw)
    errors.append(ErrorInfo(
        node="analyze_images",
        message=f"VLM returned unparseable content for {image_id}; using keyword fallback",
        severity=ErrorSeverity.WARNING,
        category=ErrorCategory.PARSE_FAILURE,
    ))
    fallback = fallback_extract(raw, image_id, claimed_issue)
    return (fallback, raw)
