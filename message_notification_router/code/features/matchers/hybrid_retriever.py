"""
features/matchers/hybrid_retriever.py

Hybrid evidence retrieval that combines multiple retrieval tiers into one
ranked list. Currently uses difflib fuzzy matching as the only ranker.

# TODO: Replace or augment difflib tier with vector similarity (e.g.,
# sentence-transformers cosine similarity) in v2 for semantic matches such
# as paraphrased scam messages not caught by character-level difflib.
"""
from features.matchers.template_matcher import find_similar_messages
from graph.state import NormalizedMessage, DataIndexes, EvidenceItem
from dataio.normalizer import normalize_text


def hybrid_retrieve(
    message: NormalizedMessage,
    indexes: DataIndexes,
    datasets: dict,
    max_count: int = 10,
    fuzzy_threshold: float = 0.72,
) -> list[EvidenceItem]:
    """
    Retrieve candidate evidence items using a two-tier cascade:
      Tier 1 - difflib fuzzy match against full history (threshold ≥ 0.72)
      Tier 2 - same media_id exact match from the media usage index

    Returns up to max_count EvidenceItem objects, deduplicated, sorted by
    similarity score descending. The evidence_selector then applies stricter
    preference ordering to pick the final top-3.

    # TODO: Add vector similarity as Tier 1.5 in v2 for semantic paraphrase
    # detection (e.g., sentence-transformers all-MiniLM-L6-v2).
    """
    seen: set[str] = set()
    results: list[EvidenceItem] = []

    hist_records = datasets.get("message_history", [])
    history_texts: list[tuple[str, str]] = [
        (str(r.get("message_id")), normalize_text(str(r.get("message_text", ""))))
        for r in hist_records
    ]

    # Tier 1: difflib fuzzy matches
    matches = find_similar_messages(
        message.normalized_text,
        history_texts,
        threshold=fuzzy_threshold,
        top_k=max_count,
    )
    for msg_id, score in matches:
        if msg_id not in seen:
            retrieval_type = "exact" if score >= 0.95 else "fuzzy"
            results.append(EvidenceItem(
                message_id=msg_id,
                retrieval_type=retrieval_type,
                similarity_score=score,
            ))
            seen.add(msg_id)

    # Tier 2: same media_id
    if message.media_id and len(results) < max_count:
        for mid in indexes.media_usage.get(message.media_id, []):
            if mid not in seen:
                results.append(EvidenceItem(
                    message_id=mid,
                    retrieval_type="same_media",
                    similarity_score=0.90,
                ))
                seen.add(mid)
                if len(results) >= max_count:
                    break

    # Sort by score descending; exact > fuzzy > same_media by numeric value
    results.sort(key=lambda e: e.similarity_score, reverse=True)
    return results[:max_count]
