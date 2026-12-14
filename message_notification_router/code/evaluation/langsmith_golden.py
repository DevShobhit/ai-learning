"""
evaluation/langsmith_golden.py - Create a LangSmith golden dataset from sample_messages.csv.

Reads dataset/sample_messages.csv (30 labeled golden messages) and creates
a LangSmith dataset with each row as an example. Inputs are the message
features; outputs are the golden labels (action, message_type, reason,
confidence, evidence_message_ids).

Usage:
    uv run python code/evaluation/langsmith_golden.py
    uv run python code/evaluation/langsmith_golden.py --dataset-name hackerrank-router-golden
    uv run python code/evaluation/langsmith_golden.py --dry-run

Requires LANGSMITH_API_KEY in the environment (or .env file).
"""
from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

GOLDEN_CSV = Path(__file__).parent.parent.parent / "dataset" / "sample_messages.csv"
DATASET_NAME = "hackerrank-router-golden"

INPUT_COLUMNS = [
    "message_id",
    "user_id",
    "conversation_type",
    "group_id",
    "business_id",
    "sender_user_id",
    "created_at",
    "message_text",
    "media_type",
    "media_id",
    "forwarded_count",
]

OUTPUT_COLUMNS = [
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]


def _load_golden_rows(csv_path: str) -> list[dict]:
    rows: list[dict] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _build_example(row: dict) -> dict:
    inputs = {col: row.get(col, "") for col in INPUT_COLUMNS}
    outputs = {col: row.get(col, "") for col in OUTPUT_COLUMNS}
    return {"inputs": inputs, "outputs": outputs}


def create_golden_dataset(
    dataset_name: str = DATASET_NAME,
    csv_path: str = str(GOLDEN_CSV),
    description: str = "Golden dataset for Message Notification Router evaluation.",
) -> int:
    from config.settings import settings

    if not settings.langsmith_api_key:
        logger.warning(
            "[langsmith_golden] LANGSMITH_API_KEY not set - cannot create dataset."
        )
        return 0

    try:
        from langsmith import Client
    except ImportError:
        logger.warning("[langsmith_golden] langsmith package not installed - skipping.")
        return 0

    rows = _load_golden_rows(csv_path)
    if not rows:
        logger.warning("[langsmith_golden] No rows found in %s", csv_path)
        return 0

    client = Client(api_key=settings.langsmith_api_key)

    try:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=description,
        )
        logger.info(
            "[langsmith_golden] Created dataset '%s' (id=%s)",
            dataset_name,
            dataset.id,
        )
    except Exception as exc:
        logger.warning(
            "[langsmith_golden] Failed to create dataset '%s': %s", dataset_name, exc
        )
        return 0

    count = 0
    for row in rows:
        example = _build_example(row)
        try:
            client.create_example(
                inputs=example["inputs"],
                outputs=example["outputs"],
                dataset_id=dataset.id,
            )
            count += 1
        except Exception as exc:
            logger.warning(
                "[langsmith_golden] Failed to add example msg=%s: %s",
                row.get("message_id", "unknown"),
                exc,
            )

    logger.info(
        "[langsmith_golden] Added %d examples to dataset '%s'.", count, dataset_name
    )
    return count


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a LangSmith golden dataset from sample_messages.csv."
    )
    parser.add_argument(
        "--dataset-name",
        default=DATASET_NAME,
        help="Name for the LangSmith dataset (default: hackerrank-router-golden)",
    )
    parser.add_argument(
        "--csv-path",
        default=str(GOLDEN_CSV),
        help="Path to sample_messages.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print rows that would be added without calling the API",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    if args.dry_run:
        rows = _load_golden_rows(args.csv_path)
        print(f"Dry run: {len(rows)} rows would be added to dataset '{args.dataset_name}'")
        for row in rows:
            print(f"  msg={row.get('message_id')} action={row.get('action')} type={row.get('message_type')}")
        return

    count = create_golden_dataset(dataset_name=args.dataset_name, csv_path=args.csv_path)
    if count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()