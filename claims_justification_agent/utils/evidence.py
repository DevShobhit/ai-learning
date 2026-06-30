import logging
import re
from typing import Dict, List, Optional, Set, Tuple

from models import EvidenceStatus, ImageAnalysis

logger = logging.getLogger(__name__)


ISSUE_TYPE_FAMILIES = {
    "dent": {"dent", "dents", "ding"},
    "scratch": {"scratch", "scratches", "scratched", "scuff", "scuffs", "scuff mark", "scratch mark"},
    "crack": {"crack", "cracks", "cracked", "hairline crack"},
    "glass_shatter": {"glass_shatter", "crack", "cracked", "shattered", "shatter", "broken glass", "smashed"},
    "broken_part": {"broken_part", "broken", "snapped", "separated", "detached", "cracked", "shattered"},
    "missing_part": {"missing_part", "missing", "lost", "fell off", "detached", "absent"},
    "torn_packaging": {"torn_packaging", "torn", "rip", "tear", "ripped", "shredded"},
    "crushed_packaging": {"crushed_packaging", "crush", "crushed", "smashed", "compressed", "dented"},
    "water_damage": {"water_damage", "water", "wet", "moisture", "corrosion", "rust", "liquid damage"},
    "stain": {"stain", "stained", "discolored", "discoloration", "mark", "dirty", "grease", "oil"},
    "general_damage": {"general_damage", "damage", "damaged", "wear and tear", "visible damage", "abrasion"},
}

_STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could", "this", "that",
    "these", "those", "i", "you", "he", "she", "it", "we", "they",
    "my", "your", "his", "her", "its", "our", "their", "me", "him", "us", "them",
    "in", "on", "at", "to", "for", "with", "by", "from", "of", "and", "or",
    "but", "not", "no", "so", "if", "as", "is", "it", "at", "an", "be",
    "there", "which", "their", "what", "all", "are", "was", "when", "where",
    "how", "each", "any", "about", "into", "than", "then", "also", "just",
    "only", "very", "too", "here", "there", "some", "such", "more", "most",
    "other", "over", "new", "like", "after", "before", "between", "through",
    "during", "because", "while", "both", "each", "few", "many", "much",
    "own", "same", "so", "than", "too", "very", "just", "also", "well",
    "even", "still", "already", "yet", "now", "then", "here", "there",
    "one", "two", "three", "first", "second", "could", "would", "should",
    "may", "might", "shall", "will", "must", "need", "dare", "used",
    "get", "got", "make", "made", "take", "took", "see", "seen", "look",
    "show", "shows", "shown", "seem", "appear", "appears",
    "which", "whose", "whom", "who",
    "please", "thank", "thanks", "regards", "sincerely",
    "image", "images", "photo", "photos", "picture", "pictures",
    "camera", "view", "angle", "left", "right", "top", "bottom", "side",
    "front", "back", "rear", "inside", "outside",
}


def available_families_for_object(claim_object: str) -> Set[str]:
    object_lower = claim_object.lower()
    if object_lower in ("car", "vehicle", "automotive", "truck", "suv", "van"):
        return {
            "dent", "scratch", "crack", "glass_shatter", "broken_part",
            "missing_part", "general_damage",
        }
    if object_lower in ("laptop", "computer", "notebook", "macbook", "tablet"):
        return {
            "crack", "broken_part", "missing_part", "water_damage",
            "stain", "general_damage",
        }
    if object_lower in ("package", "box", "parcel", "shipment", "envelope"):
        return {
            "torn_packaging", "crushed_packaging", "broken_part",
            "missing_part", "water_damage", "stain", "general_damage",
        }
    return set(ISSUE_TYPE_FAMILIES.keys())


def find_requirement(evidence_requirements: List[Dict[str, str]], issue: str, claim_object: str) -> Dict[str, str]:
    if not evidence_requirements:
        return {}
    issue_lower = issue.lower().strip()
    obj_lower = claim_object.lower().strip()

    for req in evidence_requirements:
        req_issue = req.get("issue_type", "").lower().strip()
        req_obj = req.get("claim_object", "").lower().strip()
        if req_issue == issue_lower and req_obj == obj_lower:
            return req

    for req in evidence_requirements:
        req_issue = req.get("issue_type", "").lower().strip()
        if req_issue == issue_lower and not req.get("claim_object", "").strip():
            return req

    for req in evidence_requirements:
        req_obj = req.get("claim_object", "").lower().strip()
        if req_obj == obj_lower or req_obj in obj_lower or obj_lower in req_obj:
            return req

    return evidence_requirements[0] if evidence_requirements else {}


def _parse_requirement_params(
    requirement: Dict[str, str],
) -> Tuple[int, float]:
    """Extract min_images and weight from a requirement dict."""
    try:
        min_images = int(requirement.get("min_images", "1"))
    except ValueError:
        min_images = 1

    try:
        weight = float(requirement.get("weight", "1.0"))
    except ValueError:
        weight = 1.0

    return min_images, weight


def _resolve_target_issue(
    requirement_family: str,
    claim_object: str,
) -> str:
    """Resolve the target issue type, falling back through ISSUE_TYPE_FAMILIES if needed."""
    families = available_families_for_object(claim_object)
    target_issue = requirement_family
    if target_issue not in families:
        for fam, keywords in ISSUE_TYPE_FAMILIES.items():
            if target_issue in keywords:
                target_issue = fam
                break
    return target_issue


def _find_matching_damage_issues(
    damage_found_issues: Set[str],
    target_issue: str,
) -> Set[str]:
    """Find overlap between detected damage issues and the target issue family."""
    matching = damage_found_issues & ISSUE_TYPE_FAMILIES.get(target_issue, {target_issue})
    if not matching:
        for m in damage_found_issues:
            for fam, members in ISSUE_TYPE_FAMILIES.items():
                if m in members and fam == target_issue:
                    matching = {m}
                    break
            if matching:
                break
    return matching


def evaluate_against_requirement(
    requirement: Dict[str, str],
    analyses: List[ImageAnalysis],
) -> EvidenceStatus:
    if not requirement:
        return EvidenceStatus(evidence_standard_met=False, evidence_standard_met_reason="No evidence requirement found")

    has_damage = any(a.damage_visible for a in analyses if a.damage_visible is not None)
    image_count = len(analyses)
    min_images, _weight = _parse_requirement_params(requirement)

    damage_found_issues = {
        a.issue_detected for a in analyses
        if a.damage_visible and a.issue_detected
    }
    requirement_family = requirement.get("issue_type", "").lower().strip()
    target_issue = _resolve_target_issue(requirement_family, requirement.get("claim_object", ""))

    if not has_damage:
        return EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason=f"No damage visible across {image_count} image(s); need {min_images} with damage",
        )

    if image_count < min_images:
        return EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason=f"Only {image_count} image(s) provided; requirement needs {min_images}",
        )

    matching = _find_matching_damage_issues(damage_found_issues, target_issue)

    if matching:
        return EvidenceStatus(
            evidence_standard_met=True,
            evidence_standard_met_reason=f"Evidence standard met: {', '.join(matching)} found across {image_count} images",
        )
    else:
        return EvidenceStatus(
            evidence_standard_met=False,
            evidence_standard_met_reason=f"No evidence of '{requirement_family}' found in detected issues: {damage_found_issues if damage_found_issues else 'none'}",
        )


def features_overlap(features_a: str, features_b: str) -> float:
    def tokenize(text: str) -> Set[str]:
        tokens = re.findall(r'[a-zA-Z]+', text.lower())
        return {t for t in tokens if t not in _STOPWORDS and len(t) > 2}
    set_a = tokenize(features_a)
    set_b = tokenize(features_b)
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    return len(intersection) / max(len(set_a), len(set_b))


def check_cross_image_consistency(analyses: List[ImageAnalysis]) -> Optional[Dict]:
    if not analyses or len(analyses) < 2:
        return None

    key_features = [
        a.key_identification_feature
        for a in analyses
        if a.key_identification_feature and a.key_identification_feature.lower() != "not provided"
    ]

    if len(key_features) >= 2:
        overlap_ratios = []
        for i in range(len(key_features)):
            for j in range(i + 1, len(key_features)):
                ratio = features_overlap(key_features[i], key_features[j])
                overlap_ratios.append(ratio)

        if overlap_ratios:
            avg_overlap = sum(overlap_ratios) / len(overlap_ratios)
            if avg_overlap >= 0.3:
                return {
                    "consistent": True,
                    "reason": f"Key features match (overlap={avg_overlap:.2f})",
                    "confidence": "high" if avg_overlap >= 0.5 else "medium",
                }

    descriptions = [a.description for a in analyses if a.description]
    if len(descriptions) >= 2:
        color_pattern = r'\b(silver|black|white|blue|red|green|gray|grey|gold|brown|dark|light|metallic|matte|glossy)\b'
        env_pattern = r'\b(parking lot|garage|outdoor|indoor|driveway|street|road|sidewalk|warehouse|office|home|room|table|desk|floor)\b'

        color_sets = []
        env_sets = []
        for desc in descriptions:
            colors = set(re.findall(color_pattern, desc.lower()))
            envs = set(re.findall(env_pattern, desc.lower()))
            color_sets.append(colors)
            env_sets.append(envs)

        color_matches = sum(1 for i in range(len(color_sets)) for j in range(i + 1, len(color_sets)) if color_sets[i] & color_sets[j])
        env_matches = sum(1 for i in range(len(env_sets)) for j in range(i + 1, len(env_sets)) if env_sets[i] & env_sets[j])

        total_pairs = max(len(descriptions) * (len(descriptions) - 1) // 2, 1)
        color_ratio = color_matches / total_pairs
        env_ratio = env_matches / total_pairs

        if color_ratio > 0 or env_ratio > 0:
            return {
                "consistent": True,
                "reason": f"Color/environment match: colors={color_ratio:.1f} env={env_ratio:.1f}",
                "confidence": "medium",
            }

    return {
        "consistent": False,
        "reason": "Key features differ across images",
        "confidence": "medium",
    }
