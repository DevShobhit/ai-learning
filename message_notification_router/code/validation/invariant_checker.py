from graph.state import DecisionRow

VALID_ACTIONS = {"notify", "digest", "mute"}
VALID_TYPES = {"personal", "urgent", "event", "payment", "business_update", "promotion", "greeting", "forward", "spam", "scam", "unknown"}

def check_invariants(row: DecisionRow, history_ids: set[str]) -> list[str]:
    violations = []
    # I1: Action
    if row.action not in VALID_ACTIONS:
        violations.append(f"I1: Invalid action '{row.action}'")

    # I2: Type
    if row.message_type not in VALID_TYPES:
        violations.append(f"I2: Invalid message_type '{row.message_type}'")

    # I3: Confidence range
    if not (0.75 <= row.confidence <= 0.92):
        violations.append(f"I3: Confidence {row.confidence} outside [0.75, 0.92]")

    # I4 & I8: Evidence IDs validity
    if row.evidence_message_ids != "none":
        ids = row.evidence_message_ids.split(";")
        if len(ids) > 3:
            violations.append(f"I5: Too many evidence IDs ({len(ids)} > 3)")

        for eid in ids:
            eid_clean = eid.strip()
            if history_ids and eid_clean not in history_ids:
                violations.append(f"I4: Evidence ID '{eid_clean}' not in history")
            if not eid_clean.startswith("message_"):
                violations.append(f"I8: Evidence ID '{eid_clean}' lacks 'message_' prefix")

    # I6: Scam type must have mute action
    if row.message_type == "scam" and row.action != "mute":
        violations.append(f"I6: scam type must have action 'mute', got '{row.action}'")

    # I7: Reason length 20-150
    r_len = len(row.reason)
    if not (20 <= r_len <= 150):
        violations.append(f"I7: Reason length {r_len} outside [20, 150]")

    return violations
