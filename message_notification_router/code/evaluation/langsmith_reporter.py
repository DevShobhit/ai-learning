"""
evaluation/langsmith_reporter.py

Push holistic evaluation scores to LangSmith for traceability.
Gracefully skips if LANGSMITH_API_KEY is not set.
"""
import logging
from graph.state import DecisionRow
from config.settings import settings

logger = logging.getLogger(__name__)


def push_eval_results(
    predictions: list[DecisionRow],
    scores: list[dict],
    run_id: str,
) -> None:
    """
    Push per-message evaluation scores to the configured LangSmith project.

    If the API key is empty or the langsmith package is not installed,
    logs a warning and returns without raising.
    """
    if not settings.langsmith_api_key:
        logger.warning(
            "[langsmith_reporter] LANGSMITH_API_KEY not set - skipping push."
        )
        return

    try:
        from langsmith import Client  # type: ignore

        client = Client(api_key=settings.langsmith_api_key)

        # Build a flat feedback payload per prediction
        for score_row in scores:
            msg_id = score_row.get("message_id", "unknown")
            try:
                # LangSmith feedback: one entry per scored dimension
                for metric, value in {
                    "action_score":      score_row.get("action_score", 0.0),
                    "type_score":        score_row.get("type_score", 0.0),
                    "reason_score":      score_row.get("reason_score", 0.0),
                    "confidence_score":  score_row.get("confidence_score", 0.0),
                    "holistic_score":    score_row.get("total_score", 0.0),
                }.items():
                    client.create_feedback(
                        run_id=run_id,
                        key=metric,
                        score=value,
                        comment=f"msg={msg_id} pred={score_row.get('predicted_action')} gold={score_row.get('gold_action')}",
                        source_info={"project": settings.langsmith_project},
                    )
            except Exception as row_exc:
                logger.warning(
                    f"[langsmith_reporter] Failed to push feedback for msg={msg_id}: {row_exc}"
                )

        logger.info(
            "[langsmith_reporter] Pushed %d feedback entries to LangSmith project '%s'.",
            len(scores),
            settings.langsmith_project,
        )
    except ImportError:
        logger.warning(
            "[langsmith_reporter] langsmith package not installed - skipping push."
        )
    except Exception as exc:
        logger.warning(f"[langsmith_reporter] Push failed: {exc}")
