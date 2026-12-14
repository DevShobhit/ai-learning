import logging
from graph.state import FeatureVector, PersonalizationProfile, NormalizedMessage, DataIndexes

logger = logging.getLogger(__name__)

def extract_behavioral_features(
    message: NormalizedMessage,
    indexes: DataIndexes,
    datasets: dict
) -> tuple[dict, PersonalizationProfile]:
    u_id = message.user_id
    u_rec = None

    if "users" in datasets:
        for u in datasets["users"]:
            if str(u.get("user_id")) == u_id:
                u_rec = u
                break

    open_rate, dismiss_rate, reply_rate, report_rate = 0.5, 0.2, 0.1, 0.0
    if u_rec:
        try:
            opened = float(u_rec.get("messages_opened_30d", 0))
            dismissed = float(u_rec.get("notifications_dismissed_30d", 0))
            replied = float(u_rec.get("messages_replied_30d", 0))
            reported = float(u_rec.get("messages_reported_30d", 0))

            tot = opened + dismissed
            if tot > 0:
                open_rate = opened / tot
                dismiss_rate = dismissed / tot
            if opened > 0:
                reply_rate = replied / opened
            report_rate = reported / max(1.0, opened + dismissed)
        except (ValueError, TypeError):
            pass

    # Threshold shift computation
    shift = 0.0
    if open_rate > 0.70:
        shift = -0.15  # lower bar (easier to notify)
    elif open_rate < 0.40:
        shift = 0.20   # higher bar (harder to notify)

    profile = PersonalizationProfile(
        user_id=u_id,
        open_rate=open_rate,
        dismiss_rate=dismiss_rate,
        reply_rate=reply_rate,
        threshold_shift=shift
    )

    # Group membership extractions
    group_muted = False
    is_group_admin = False
    group_size = 0

    if message.group_id and "group_members" in datasets:
        for gm in datasets["group_members"]:
            if str(gm.get("group_id")) == message.group_id and str(gm.get("user_id")) == u_id:
                group_muted = str(gm.get("group_muted_by_user", "0")).lower() in ("1", "true", "yes")
                is_group_admin = str(gm.get("role", "")).lower() == "admin"
                break

    # Business Extractions
    biz_verified = False
    biz_domain_match = False
    biz_age = 0
    has_order = False
    opted_out = False

    if message.business_id:
        if "business_accounts" in datasets:
            for b in datasets["business_accounts"]:
                if str(b.get("business_id")) == message.business_id:
                    biz_verified = str(b.get("verified", "0")).lower() in ("1", "true", "yes")
                    official = str(b.get("official_domain", "")).strip().lower()
                    used = str(b.get("domain_used_by_sender", "")).strip().lower()
                    biz_domain_match = bool(official) and official == used
                    try:
                        biz_age = int(b.get("account_age_days", 0))
                    except ValueError:
                        pass
                    break

        key = f"{u_id}:{message.business_id}"
        if key in indexes.business_relationship:
            rel = indexes.business_relationship[key]
            opted_out = rel.get("opted_out", False)
            has_order = rel.get("has_order", False)

    res_dict = {
        "open_rate": open_rate,
        "dismiss_rate": dismiss_rate,
        "reply_rate": reply_rate,
        "report_rate": report_rate,
        "group_muted": group_muted,
        "is_group_admin": is_group_admin,
        "group_size": group_size,
        "business_verified": biz_verified,
        "business_domain_match": biz_domain_match,
        "business_account_age_days": biz_age,
        "has_recent_order": has_order,
        "opted_out": opted_out,
    }

    return res_dict, profile
