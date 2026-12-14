import os
import logging
import pandas as pd
from pathlib import Path
from exceptions import DataLoadError
from dataio.models import DataBundle

logger = logging.getLogger(__name__)

REQUIRED_FILES = [
    "messages.csv", "sample_messages.csv", "users.csv", "groups.csv",
    "group_members.csv", "business_accounts.csv", "user_business_history.csv",
    "message_history.csv", "message_events.csv", "images.csv",
    "voice_notes.csv", "daily_notification_summary.csv"
]

def validate_schema(df: pd.DataFrame, required_cols: list[str], name: str):
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise DataLoadError(f"Dataset {name} missing required columns: {missing}")

def load_all_datasets(dataset_dir: str) -> DataBundle:
    path = Path(dataset_dir)
    if not path.exists():
        raise DataLoadError(f"Dataset directory does not exist: {dataset_dir}")

    dfs = {}
    for filename in REQUIRED_FILES:
        filepath = path / filename
        if not filepath.exists():
            raise DataLoadError(f"Required CSV file missing: {filepath}")
        try:
            # Load CSV keeping string types for IDs
            df = pd.read_csv(filepath, dtype=str)
            # Fill NaN with empty string for string operations safety
            df = df.fillna("")
            dfs[filename.replace(".csv", "")] = df
            logger.debug(f"[loaders] Loaded {filename}: {len(df)} rows, cols={list(df.columns)}")
        except Exception as e:
            raise DataLoadError(f"Failed to read CSV {filepath}: {e}")

    # Validate essential schema for key dataset
    validate_schema(dfs["messages"], ["message_id", "user_id", "conversation_type", "message_text"], "messages.csv")
    validate_schema(dfs["users"], ["user_id", "do_not_disturb_window"], "users.csv")

    return DataBundle(**dfs)
