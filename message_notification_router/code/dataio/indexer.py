import logging
from collections import defaultdict
from graph.state import DataIndexes, NormalizedMessage
from dataio.models import DataBundle
from dataio.normalizer import normalize_text

logger = logging.getLogger(__name__)

def build_indexes(bundle: DataBundle, messages: list[NormalizedMessage]) -> DataIndexes:
    conv_hist = defaultdict(list)
    temp_idx = defaultdict(list)
    sender_hist = defaultdict(list)
    media_idx = defaultdict(list)
    biz_rel = {}

    hist_records = bundle.message_history.to_dict(orient="records")

    for r in hist_records:
        msg_id = str(r["message_id"])
        u_id = str(r["user_id"])
        c_type = str(r.get("conversation_type", ""))
        g_id = str(r.get("group_id", ""))
        b_id = str(r.get("business_id", ""))
        s_id = str(r.get("sender_user_id", ""))
        m_id = str(r.get("media_id", ""))
        raw_text = str(r.get("message_text", ""))
        norm_text = normalize_text(raw_text)

        conv_key = f"{u_id}:{c_type}:{g_id or b_id}"
        conv_hist[conv_key].append(msg_id)

        if norm_text:
            temp_idx[norm_text].append(msg_id)

        if s_id:
            sender_hist[f"{u_id}:{s_id}"].append(msg_id)

        if m_id:
            media_idx[m_id].append(msg_id)

    biz_records = bundle.user_business_history.to_dict(orient="records")
    for r in biz_records:
        u_id = str(r["user_id"])
        b_id = str(r["business_id"])
        key = f"{u_id}:{b_id}"
        opted_out = (
            bool(str(r.get("promotions_opted_out_at", "")).strip())
            or str(r.get("allows_promotions", "1")).strip().lower() in ("0", "false", "no")
        )
        activity = 0
        try:
            activity = int(r.get("activity_count_180d", 0))
        except (ValueError, TypeError):
            pass
        has_order = activity > 0 or any(
            kw in str(r.get("why_user_knows_account", "")).lower()
            for kw in ("order", "delivery", "purchase", "booking", "payment", "ride")
        )
        biz_rel[key] = {
            "opted_out": opted_out,
            "has_order": has_order,
            "last_interaction_date": str(r.get("last_activity_at", "")),
        }

    logger.debug(f"[indexer] Built indexes: conv_hist={len(conv_hist)}, temp_idx={len(temp_idx)}, biz_rel={len(biz_rel)}")

    return DataIndexes(
        conversation_history=dict(conv_hist),
        template_index=dict(temp_idx),
        sender_history=dict(sender_hist),
        media_usage=dict(media_idx),
        business_relationship=biz_rel
    )
