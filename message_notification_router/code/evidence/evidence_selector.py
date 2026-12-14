from graph.state import NormalizedMessage, FeatureVector, DataIndexes, EvidenceItem
from features.matchers.template_matcher import find_similar_messages
from dataio.normalizer import normalize_text

def select_evidence(
    message: NormalizedMessage,
    features: FeatureVector,
    indexes: DataIndexes,
    datasets: dict,
    max_count: int = 3
) -> list[EvidenceItem]:
    """
    Cascade preference order:
    Tier 1: Same conversation + fuzzy match >= 0.85
    Tier 2: Same media_id match
    Tier 3: Same conversation + fuzzy match >= 0.72
    Tier 4: Same sender history
    Tier 5: Same business

    # TODO: Add vector similarity as Tier 2.5 in v2 for semantic matches
    """
    evidence: list[EvidenceItem] = []
    seen_ids = set()

    hist_records = datasets.get("message_history", [])
    conv_key = f"{message.user_id}:{message.conversation_type}:{message.group_id or message.business_id}"

    # Tier 1 & 3: Fuzzy matches in history
    history_texts = [(str(r.get("message_id")), normalize_text(str(r.get("message_text", "")))) for r in hist_records]
    matches = find_similar_messages(message.normalized_text, history_texts, threshold=0.72)

    for m_id, score in matches:
        if m_id not in seen_ids:
            t_type = "exact" if score >= 0.95 else "fuzzy"
            evidence.append(EvidenceItem(message_id=m_id, retrieval_type=t_type, similarity_score=score))
            seen_ids.add(m_id)
            if len(evidence) >= max_count:
                return evidence

    # Tier 2: Same media_id
    if message.media_id and message.media_id in indexes.media_usage:
        for m_id in indexes.media_usage[message.media_id]:
            if m_id not in seen_ids:
                evidence.append(EvidenceItem(message_id=m_id, retrieval_type="same_media", similarity_score=0.90))
                seen_ids.add(m_id)
                if len(evidence) >= max_count:
                    return evidence

    # Tier 4: Same sender history
    if message.sender_user_id:
        s_key = f"{message.user_id}:{message.sender_user_id}"
        if s_key in indexes.sender_history:
            for m_id in indexes.sender_history[s_key]:
                if m_id not in seen_ids:
                    evidence.append(EvidenceItem(message_id=m_id, retrieval_type="same_sender", similarity_score=0.75))
                    seen_ids.add(m_id)
                    if len(evidence) >= max_count:
                        return evidence

    return evidence[:max_count]
