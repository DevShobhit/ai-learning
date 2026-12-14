from graph.state import EvidenceItem

EVIDENCE_BOOST = {
    "exact": 0.10,
    "fuzzy": 0.07,
    "same_media": 0.08,
    "same_sender": 0.03,
    "same_business": 0.02
}

def calibrate_confidence(
    base_confidence: float,
    evidence: list[EvidenceItem],
    all_signals_agree: bool = True
) -> float:
    e_boost = 0.0
    if evidence:
        top_ev = evidence[0]
        e_boost = EVIDENCE_BOOST.get(top_ev.retrieval_type, 0.02)

    a_boost = 0.05 if all_signals_agree else 0.0

    raw_conf = base_confidence + e_boost + a_boost
    return max(0.75, min(0.92, raw_conf))
