from graph.state import FeatureVector, GateResult

def evaluate_gates(features: FeatureVector, message_type: str) -> GateResult | None:
    # G2: Group muted + non-urgent
    if features.group_muted and message_type not in ("urgent", "personal"):
        action = "mute" if message_type in ("promotion", "greeting", "forward", "spam") else "digest"
        return GateResult(gate_name="group_muted", action=action, weight=8.0, reason_hint="User muted this group")

    # G3: Business opt-out + promotion
    if features.opted_out and message_type == "promotion":
        return GateResult(gate_name="business_opt_out", action="mute", weight=8.0, reason_hint="User opted out of promotions")

    # G4: DND quiet hours + non-urgent
    if features.in_dnd_window and message_type not in ("urgent", "personal"):
        return GateResult(gate_name="dnd_quiet_hours", action="digest", weight=8.0, reason_hint="Message arrived during quiet hours")

    # G5: Rescue gate for trusted senders
    if features.has_recent_order and features.business_verified and message_type in ("urgent", "event", "payment"):
        return GateResult(gate_name="trusted_rescue", action="notify", weight=8.0, reason_hint="Verified business update for recent order")

    return None
