from typing import Literal
from graph.state import FeatureVector, GateResult

CONTENT_NUDGES = {
    "urgent":          ("notify", 0.85),
    "event":           ("notify", 0.75),
    "personal":        ("notify", 0.70),
    "payment":         ("notify", 0.75),
    "forward":         ("mute", 0.60),
    "promotion":       ("digest", 0.65),
    "greeting":        ("digest", 0.65),
    "business_update": ("digest", 0.70),
    "spam":            ("mute", 0.85),
    "scam":            ("mute", 0.90),
    "unknown":         ("digest", 0.60),
}

def decide_action(
    message_type: str,
    features: FeatureVector,
    gate_result: GateResult | None
) -> tuple[Literal["notify", "digest", "mute"], float]:
    if gate_result:
        return gate_result.action, 0.85

    base_action, base_conf = CONTENT_NUDGES.get(message_type, ("digest", 0.75))

    # Apply per-user threshold shift for non-urgent/non-safety decisions
    if message_type not in ("urgent", "scam", "spam", "payment") and features.personalization:
        shift = features.personalization.threshold_shift
        if shift > 0 and base_action == "notify":
            # Heavy dismisser: downgrade notify to digest
            return "digest", base_conf
        elif shift < 0 and base_action == "digest":
            # Heavy opener: upgrade digest to notify
            return "notify", base_conf

    return base_action, base_conf
