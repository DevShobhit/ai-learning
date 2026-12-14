"""
evaluation/main.py - Evaluation entry point.

Usage:
    python code/evaluation/main.py

Loads dataset/output.csv (predictions) and dataset/sample_messages.csv
(30 golden samples), scores them with the holistic formula, caches the
result by output CSV hash, and prints a summary table.

Optionally pushes scores to LangSmith if LANGSMITH_API_KEY is set.
"""
import csv
import sys
import uuid
import logging
from pathlib import Path

# Ensure code/ is on sys.path when invoked as `python code/evaluation/main.py`
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings
from graph.state import DecisionRow
from evaluation.holistic_scorer import holistic_score
from evaluation.eval_cache import EvalCache
from evaluation.langsmith_reporter import push_eval_results

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

VALID_ACTIONS = {"notify", "digest", "mute"}
VALID_TYPES = {
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown",
}


def _load_decision_rows(csv_path: str) -> list[DecisionRow]:
    """Parse a CSV file into DecisionRow objects. Skips malformed rows."""
    rows: list[DecisionRow] = []
    path = Path(csv_path)
    if not path.exists():
        logger.error(f"[eval] File not found: {csv_path}")
        return rows

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, raw in enumerate(reader, start=2):  # line 1 = header
            try:
                action = raw.get("action", "digest").strip()
                msg_type = raw.get("message_type", "unknown").strip()
                # Normalise invalid values so DecisionRow doesn't throw
                if action not in VALID_ACTIONS:
                    action = "digest"
                if msg_type not in VALID_TYPES:
                    msg_type = "unknown"
                rows.append(DecisionRow(
                    message_id=str(raw["message_id"]).strip(),
                    action=action,
                    message_type=msg_type,
                    reason=str(raw.get("reason", "")).strip() or "No reason provided.",
                    confidence=float(raw.get("confidence", 0.80) or 0.80),
                    evidence_message_ids=str(raw.get("evidence_message_ids", "none")).strip() or "none",
                ))
            except Exception as exc:
                logger.warning(f"[eval] Skipping malformed row at line {i}: {exc}")
    return rows


def _print_table(scores: list[dict], aggregate: dict) -> None:
    """Print a concise score table to stdout."""
    header = f"{'MSG_ID':<15} {'ACTION':>6} {'TYPE':>6} {'REASON':>6} {'CONF':>6} {'TOTAL':>6}  PRED_ACTION  GOLD_ACTION"
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for s in sorted(scores, key=lambda x: x["total_score"]):
        print(
            f"{s['message_id']:<15} "
            f"{s['action_score']:>6.2f} "
            f"{s['type_score']:>6.2f} "
            f"{s['reason_score']:>6.2f} "
            f"{s['confidence_score']:>6.2f} "
            f"{s['total_score']:>6.3f}  "
            f"{s['predicted_action']:<12} "
            f"{s['gold_action']}"
        )
    print(sep)
    print(
        f"{'AGGREGATE':<15} "
        f"{aggregate.get('action_accuracy', 0):>6.2f} "
        f"{aggregate.get('type_accuracy', 0):>6.2f} "
        f"{aggregate.get('reason_quality', 0):>6.2f} "
        f"{aggregate.get('confidence_accuracy', 0):>6.2f} "
        f"{aggregate.get('holistic_score', 0):>6.3f}  "
        f"n={aggregate.get('n', 0)}"
    )
    print(f"{sep}\n")


def main() -> None:
    dataset_dir = Path(settings.dataset_dir)
    output_csv = str(dataset_dir / "output.csv")
    golden_csv = str(dataset_dir / "sample_messages.csv")

    # Load predictions
    predictions = _load_decision_rows(output_csv)
    if not predictions:
        logger.error("[eval] output.csv is empty or missing - run the pipeline first.")
        sys.exit(1)
    logger.info("[eval] Loaded %d prediction rows.", len(predictions))

    # Load golden samples
    golden = _load_decision_rows(golden_csv)
    if not golden:
        logger.error("[eval] sample_messages.csv has no valid rows.")
        sys.exit(1)
    logger.info("[eval] Loaded %d golden samples.", len(golden))

    # Cache check - keyed by output.csv content
    output_content = Path(output_csv).read_text(encoding="utf-8")
    cache = EvalCache()
    cached_result = cache.get(output_content)
    if cached_result:
        print("\n(cached)\n")
        _print_table(cached_result["per_message"], cached_result["aggregate"])
        return

    # Run scoring
    result = holistic_score(predictions, golden)
    per_message = result["per_message"]
    aggregate = result["aggregate"]

    # Cache result
    cache.set(output_content, result)

    # LangSmith push
    run_id = str(uuid.uuid4())
    push_eval_results(predictions, per_message, run_id)

    # Print table
    _print_table(per_message, aggregate)


if __name__ == "__main__":
    main()
