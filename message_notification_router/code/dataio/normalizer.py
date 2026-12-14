import unicodedata
import re
from datetime import datetime, time
from graph.state import NormalizedMessage
from dataio.models import DataBundle

def normalize_text(text: str) -> str:
    if not text:
        return ""
    # NFKC Normalization + collapse whitespace
    normalized = unicodedata.normalize("NFKC", text)
    collapsed = re.sub(r"\s+", " ", normalized).strip()
    return collapsed

def parse_dnd_window(dnd_str: str) -> tuple[time, time] | None:
    if not dnd_str or "-" not in dnd_str:
        return None
    try:
        start_str, end_str = dnd_str.split("-")
        s_h, s_m = map(int, start_str.strip().split(":"))
        e_h, e_m = map(int, end_str.strip().split(":"))
        return (time(s_h, s_m), time(e_h, e_m))
    except Exception:
        return None

def normalize_message(raw_row: dict) -> NormalizedMessage:
    raw_text = str(raw_row.get("message_text", ""))
    norm_text = normalize_text(raw_text)

    created_at_str = str(raw_row.get("created_at", ""))
    try:
        created_at = datetime.fromisoformat(created_at_str)
    except Exception:
        created_at = datetime.now()

    f_count = raw_row.get("forwarded_count", "0")
    try:
        forwarded_count = int(f_count) if f_count else 0
    except ValueError:
        forwarded_count = 0

    return NormalizedMessage(
        message_id=str(raw_row["message_id"]),
        user_id=str(raw_row["user_id"]),
        conversation_type=raw_row.get("conversation_type", "personal"),
        group_id=str(raw_row.get("group_id", "")) or None,
        business_id=str(raw_row.get("business_id", "")) or None,
        sender_user_id=str(raw_row.get("sender_user_id", "")) or None,
        created_at=created_at,
        message_text=raw_text,
        media_type=raw_row.get("media_type", "") or "",
        media_id=str(raw_row.get("media_id", "")) or None,
        forwarded_count=forwarded_count,
        normalized_text=norm_text
    )

def normalize_all_messages(bundle: DataBundle) -> list[NormalizedMessage]:
    records = bundle.messages.to_dict(orient="records")
    return [normalize_message(r) for r in records]
