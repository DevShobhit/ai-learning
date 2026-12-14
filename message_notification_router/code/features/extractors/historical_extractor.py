from graph.state import NormalizedMessage, DataIndexes
from features.matchers.template_matcher import find_similar_messages
from dataio.normalizer import normalize_text

def _derive_reaction_type(ev: dict) -> str:
    """Derive a single reaction_type string from the boolean columns in message_events.csv."""
    if _is_truthy(ev.get("message_reported")):
        return "reported"
    if _is_truthy(ev.get("muted_after_message")):
        return "muted"
    if _is_truthy(ev.get("message_replied")):
        return "replied"
    if _is_truthy(ev.get("message_opened")):
        return "opened"
    if _is_truthy(ev.get("notification_dismissed")):
        return "dismissed"
    return "none"

def _is_truthy(val) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes")

def _reaction_time_to_seconds(ev: dict) -> int:
    """Convert reaction_time_minutes (dataset) to seconds."""
    try:
        return int(float(ev.get("reaction_time_minutes", 60))) * 60
    except (ValueError, TypeError):
        return 3600

def get_reaction_time_modifier(reaction_type: str, reaction_time_seconds: int) -> float:
    if reaction_type == "replied":
        if reaction_time_seconds < 300:
            return 1.0
        elif reaction_time_seconds < 1800:
            return 0.85
        else:
            return 0.70
    elif reaction_type == "opened":
        if reaction_time_seconds < 120:
            return 0.80
        else:
            return 0.60
    elif reaction_type == "dismissed":
        if reaction_time_seconds < 10:
            return 1.0
        else:
            return 0.75
    else:
        return 1.0

def extract_historical_features(
    message: NormalizedMessage,
    indexes: DataIndexes,
    datasets: dict
) -> dict:
    history_texts = []
    hist_records = datasets.get("message_history", [])

    # Build tuples of (msg_id, norm_text) for matching
    for r in hist_records:
        history_texts.append((str(r.get("message_id")), normalize_text(str(r.get("message_text", "")))))

    matches = find_similar_messages(message.normalized_text, history_texts, threshold=0.72)

    top_score = 0.0
    reaction_mode = "none"
    evidence_count = len(matches)

    if matches:
        top_msg_id, base_score = matches[0]
        # Look up event reaction for top match
        events = datasets.get("message_events", [])
        top_event = None
        for ev in events:
            if str(ev.get("message_id")) == top_msg_id and str(ev.get("user_id")) == message.user_id:
                top_event = ev
                break

        if top_event:
            r_type = _derive_reaction_type(top_event)
            r_time = _reaction_time_to_seconds(top_event)

            mod = get_reaction_time_modifier(r_type, r_time)
            top_score = base_score * mod
            reaction_mode = r_type
        else:
            top_score = base_score

    return {
        "template_match_score": top_score,
        "reaction_mode": reaction_mode,
        "evidence_count": evidence_count
    }
