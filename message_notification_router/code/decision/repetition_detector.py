from graph.state import RepetitionSpam
from features.matchers.template_matcher import find_similar_messages
from dataio.normalizer import normalize_text

def check_repetition_spam(
    message_text: str,
    user_id: str,
    datasets: dict,
    threshold: float = 0.85,
    min_count: int = 3
) -> RepetitionSpam:
    if not message_text:
        return RepetitionSpam(detected=False)

    norm_query = normalize_text(message_text)
    hist_records = datasets.get("message_history", [])

    # Filter history for this user
    user_history = [r for r in hist_records if str(r.get("user_id")) == user_id]
    history_texts = [(str(r.get("message_id")), normalize_text(str(r.get("message_text", "")))) for r in user_history]

    matches = find_similar_messages(norm_query, history_texts, threshold=threshold, top_k=10)
    if len(matches) < min_count:
        return RepetitionSpam(detected=False)

    # Check if user ever engaged (opened or replied)
    matched_ids = {m[0] for m in matches}
    events = datasets.get("message_events", [])
    user_events = [ev for ev in events if str(ev.get("message_id")) in matched_ids and str(ev.get("user_id")) == user_id]

    engaged = any(str(ev.get("reaction_type", "")).lower() in ("opened", "replied") for ev in user_events)

    if not engaged:
        return RepetitionSpam(
            detected=True,
            repetition_count=len(matches),
            signal_strength=-0.70,
            confidence=0.90,
            evidence_ids=list(matched_ids)[:3]
        )

    return RepetitionSpam(detected=False)
