import difflib

def find_similar_messages(
    query_text: str,
    history_texts: list[tuple[str, str]],  # list of (msg_id, normalized_text)
    threshold: float = 0.72,
    top_k: int = 10
) -> list[tuple[str, float]]:
    """
    Use SequenceMatcher for fuzzy matching.

    # TODO: Replace with vector similarity (e.g., sentence-transformers) in v2
    # Difflib is O(n*m) per pair which is acceptable for ~400 history messages.
    """
    if not query_text or not history_texts:
        return []

    results = []
    matcher = difflib.SequenceMatcher(None, query_text, "")

    for msg_id, h_text in history_texts:
        if not h_text:
            continue
        matcher.set_seq2(h_text)
        ratio = matcher.ratio()
        if ratio >= threshold:
            results.append((msg_id, ratio))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]
