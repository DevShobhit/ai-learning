from graph.state import FeatureVector, GateResult

REASON_TEMPLATES = {
    "notify_urgent": "A trusted sender sent a time-sensitive update that should interrupt the user.",
    "notify_event": "A sender sent a operational or event update that the user is likely to need immediately.",
    "notify_personal": "The sender directly asks this user for a response or action.",
    "notify_business_update": "A verified business is sending an update that matches the user's recent activity.",
    "digest_promotion": "The message is promotional but matches a topic or business the user has engaged with.",
    "digest_event": "The message is useful group information, but it is not urgent enough to interrupt the user.",
    "digest_greeting": "The message is a harmless greeting that can be read later.",
    "digest_personal": "The message is safe casual chat with no urgent action required.",
    "digest_business_update": "A verified business is sending a legitimate but non-urgent update.",
    "mute_greeting": "The sender has a pattern of repeated forwards or greetings that the user usually ignores.",
    "mute_forward": "The sender has a pattern of repeated forwards that the user usually ignores.",
    "mute_promotion": "The user has opted out of or repeatedly dismissed similar marketing messages.",
    "mute_scam": "The message asks for urgent OTP or verification details through a suspicious flow.",
    "mute_spam": "The user has opted out of or repeatedly dismissed similar promotional messages.",
    "default_notify": "Important notification requiring immediate user attention.",
    "default_digest": "Informational content batched for quiet delivery.",
    "default_mute": "Suppressed low-value, repetitive, or unwanted communication."
}

def generate_reason(
    action: str,
    message_type: str,
    features: FeatureVector | None,
    gate_result: GateResult | None
) -> str:
    if gate_result and gate_result.reason_hint:
        reason = gate_result.reason_hint
    else:
        key = f"{action}_{message_type}"
        reason = REASON_TEMPLATES.get(key, REASON_TEMPLATES.get(f"default_{action}", "Routing decision made based on contextual analysis."))

    # Ensure length constraint: 20-150 chars
    if len(reason) < 20:
        reason = reason + " Processing completed normally."
    if len(reason) > 150:
        reason = reason[:147] + "..."

    return reason
