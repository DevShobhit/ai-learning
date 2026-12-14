import re
from datetime import time
from graph.state import NormalizedMessage
from dataio.normalizer import parse_dnd_window

URGENCY_KEYWORDS = frozenset(["urgent", "immediately", "deadline", "asap", "emergency", "tonight", "now", "quick"])
PAYMENT_KEYWORDS = frozenset(["pay", "payment", "transfer", "otp", "fee", "penalty", "fine", "bank", "due"])

def extract_contextual_features(
    message: NormalizedMessage,
    datasets: dict
) -> dict:
    u_id = message.user_id
    u_rec = None
    if "users" in datasets:
        for u in datasets["users"]:
            if str(u.get("user_id")) == u_id:
                u_rec = u
                break

    in_dnd = False
    if u_rec:
        s_str = str(u_rec.get("quiet_hours_start", ""))
        e_str = str(u_rec.get("quiet_hours_end", ""))
        if s_str and e_str:
            dnd = parse_dnd_window(f"{s_str}-{e_str}")
            if dnd:
                start_t, end_t = dnd
                msg_t = message.created_at.time()
                if start_t > end_t:  # Crosses midnight (e.g. 22:00 to 07:00)
                    in_dnd = msg_t >= start_t or msg_t <= end_t
                else:
                    in_dnd = start_t <= msg_t <= end_t

    tokens = set(re.findall(r"\w+", message.normalized_text.lower()))
    has_urgency = bool(tokens & URGENCY_KEYWORDS)
    has_payment = bool(tokens & PAYMENT_KEYWORDS)

    return {
        "in_dnd_window": in_dnd,
        "hour_of_day": message.created_at.hour,
        "has_urgency_keyword": has_urgency,
        "has_payment_keyword": has_payment,
        "forwarded_count": message.forwarded_count
    }
