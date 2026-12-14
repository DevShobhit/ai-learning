"""
evaluation/holistic_scorer.py

Weighted holistic scoring against golden samples.

Score = 0.40 * action + 0.25 * type + 0.20 * reason + 0.15 * confidence

Type hierarchy (adjacent types score 0.5 instead of 0.0):
  scam -> spam -> urgent -> event -> payment ->
  business_update -> promotion -> greeting -> forward -> personal -> unknown
"""
import logging
from graph.state import DecisionRow

logger = logging.getLogger(__name__)

# Type hierarchy ordered highest to lowest priority
TYPE_HIERARCHY = [
    "scam", "spam", "urgent", "event", "payment",
    "business_update", "promotion", "greeting", "forward", "personal", "unknown",
]
_TYPE_RANK = {t: i for i, t in enumerate(TYPE_HIERARCHY)}


def score_action(predicted: str, gold: str) -> float:
    """Exact match only - action is categorical."""
    return 1.0 if predicted == gold else 0.0


def score_type(predicted: str, gold: str) -> float:
    """Exact match: 1.0; adjacent in hierarchy: 0.5; otherwise 0.0."""
    if predicted == gold:
        return 1.0
    p_rank = _TYPE_RANK.get(predicted, -1)
    g_rank = _TYPE_RANK.get(gold, -1)
    if p_rank >= 0 and g_rank >= 0 and abs(p_rank - g_rank) == 1:
        return 0.5
    return 0.0


def score_reason(predicted: str, gold: str) -> float:
    """
    Heuristic reason scorer (no LLM judge - deterministic for speed & cost).

    Rubric:
      +0.40  if any gold keyword appears in the predicted reason
      +0.30  if predicted length is in the expected range (20-150 chars)
      +0.30  if action-consistent keyword present (notify/digest/mute language)

    Returns a value in [0.0, 1.0].
    """
    score = 0.0
    p_lower = predicted.lower()
    g_lower = gold.lower()

    # Keyword overlap: split gold into tokens, check presence in predicted
    gold_tokens = set(g_lower.split())
    pred_tokens = set(p_lower.split())
    # Ignore stop words
    stops = {"the", "a", "an", "is", "in", "of", "to", "for", "and", "or", "with", "has", "been"}
    meaningful_gold = gold_tokens - stops
    if meaningful_gold:
        overlap_rate = len(meaningful_gold & pred_tokens) / len(meaningful_gold)
        score += 0.40 * min(overlap_rate * 2, 1.0)  # partial credit, capped at 0.40

    # Length check
    if 20 <= len(predicted) <= 150:
        score += 0.30

    # Action-consistent language
    action_signals = {
        "urgent": ["urgent", "immediate", "time-sensitive", "interrupt"],
        "suppress": ["suppress", "mute", "unsafe", "scam", "spam", "repetitive", "opted out"],
        "batch": ["batch", "later", "digest", "not urgent", "quiet", "promotional"],
    }
    for _group, keywords in action_signals.items():
        if any(k in p_lower for k in keywords):
            score += 0.30
            break

    return min(score, 1.0)


def score_confidence(predicted: float, gold: float) -> float:
    """Penalty proportional to absolute difference, clamped to [0, 1]."""
    diff = abs(predicted - gold)
    return max(0.0, 1.0 - diff * 5.0)


def score_row(predicted: DecisionRow, gold: DecisionRow) -> dict:
    """Score a single predicted row against its golden counterpart."""
    a = score_action(predicted.action, gold.action)
    t = score_type(predicted.message_type, gold.message_type)
    r = score_reason(predicted.reason, gold.reason)

    # Parse confidence - gold may store as float or string
    try:
        gold_conf = float(gold.confidence)
    except (TypeError, ValueError):
        gold_conf = 0.80

    c = score_confidence(float(predicted.confidence), gold_conf)
    total = 0.40 * a + 0.25 * t + 0.20 * r + 0.15 * c

    return {
        "message_id": predicted.message_id,
        "action_score": round(a, 4),
        "type_score": round(t, 4),
        "reason_score": round(r, 4),
        "confidence_score": round(c, 4),
        "total_score": round(total, 4),
        "predicted_action": predicted.action,
        "gold_action": gold.action,
        "predicted_type": predicted.message_type,
        "gold_type": gold.message_type,
    }


def holistic_score(
    predictions: list[DecisionRow],
    golden: list[DecisionRow],
) -> dict:
    """
    Score all predictions against golden samples.

    Only message IDs present in both lists are scored. Returns per-message
    scores and aggregate metrics.
    """
    gold_map = {g.message_id: g for g in golden}
    pred_map = {p.message_id: p for p in predictions}

    per_message = []
    for msg_id, gold_row in gold_map.items():
        if msg_id not in pred_map:
            logger.warning(f"[holistic_scorer] Missing prediction for golden msg={msg_id}")
            # Penalise with zero score
            per_message.append({
                "message_id": msg_id,
                "action_score": 0.0,
                "type_score": 0.0,
                "reason_score": 0.0,
                "confidence_score": 0.0,
                "total_score": 0.0,
                "predicted_action": "MISSING",
                "gold_action": gold_row.action,
                "predicted_type": "MISSING",
                "gold_type": gold_row.message_type,
            })
            continue
        per_message.append(score_row(pred_map[msg_id], gold_row))

    n = len(per_message)
    if n == 0:
        return {"per_message": [], "aggregate": {}, "n": 0}

    def _avg(key: str) -> float:
        return round(sum(r[key] for r in per_message) / n, 4)

    aggregate = {
        "n": n,
        "action_accuracy":     _avg("action_score"),
        "type_accuracy":       _avg("type_score"),
        "reason_quality":      _avg("reason_score"),
        "confidence_accuracy": _avg("confidence_score"),
        "holistic_score":      _avg("total_score"),
    }

    logger.info(
        "[holistic_scorer] n=%d holistic=%.4f action=%.4f type=%.4f reason=%.4f conf=%.4f",
        n,
        aggregate["holistic_score"],
        aggregate["action_accuracy"],
        aggregate["type_accuracy"],
        aggregate["reason_quality"],
        aggregate["confidence_accuracy"],
    )
    return {"per_message": per_message, "aggregate": aggregate, "n": n}
