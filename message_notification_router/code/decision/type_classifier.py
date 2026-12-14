from typing import Literal
from graph.state import FeatureVector, SafetyResult, RepetitionSpam

def classify_message_type(
    features: FeatureVector,
    safety_result: SafetyResult | None,
    repetition_spam: RepetitionSpam | None,
    conversation_type: str
) -> tuple[str, float]:
    # Scam / Spam overrides
    if safety_result and safety_result.safety_level == 0:
        return "scam", 0.90
    if repetition_spam and repetition_spam.detected:
        return "spam", 0.85

    # Hierarchy-based derivation
    if features.has_urgency_keyword:
        return "urgent", 0.85
    if features.has_payment_keyword:
        return "payment", 0.80

    if conversation_type == "business":
        if features.has_recent_order:
            return "business_update", 0.85
        elif features.opted_out:
            return "promotion", 0.80
        else:
            return "promotion", 0.75

    if conversation_type == "group":
        if features.forwarded_count > 0:
            return "forward", 0.75
        return "event", 0.70

    if conversation_type == "personal":
        if features.forwarded_count > 0:
            return "forward", 0.75
        return "personal", 0.80

    return "unknown", 0.75
