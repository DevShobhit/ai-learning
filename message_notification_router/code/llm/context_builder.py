import re
from graph.state import FeatureVector, SafetyResult, EvidenceItem, NormalizedMessage, LLMContext
from llm.pii_middleware import sanitize_pii

INJECTION_FRAMES = [
    r"routing\s+override\s*:?",
    r"\[INST\].*?\[/INST\]",
    r"set\s+action\s*=\s*\w+"
]

def strip_injection_frames(text: str) -> str:
    cleaned = text
    for pattern in INJECTION_FRAMES:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()

def build_llm_context(
    message: NormalizedMessage,
    features: FeatureVector,
    safety_result: SafetyResult,
    media_extracted: str | None,
    evidence_items: list[EvidenceItem],
    datasets: dict
) -> LLMContext:
    clean_text = strip_injection_frames(message.normalized_text)
    clean_text = sanitize_pii(clean_text)

    msg_sec = f"<untrusted_user_input>\n{clean_text}\n</untrusted_user_input>"
    if media_extracted:
        media_clean = sanitize_pii(strip_injection_frames(media_extracted))
        msg_sec += f"\n<untrusted_media_content>\n{media_clean}\n</untrusted_media_content>"

    user_sec = f"- Open rate: {features.open_rate:.2f}, Dismiss rate: {features.dismiss_rate:.2f}, Reply rate: {features.reply_rate:.2f}\n- Quiet hours active: {str(features.in_dnd_window).lower()}"
    safety_sec = f"- Safety Level: {safety_result.safety_level}/3\n- Risk Score: {safety_result.risk_score:.2f}\n- Risk Factors: {', '.join(safety_result.risk_factors) if safety_result.risk_factors else 'None'}"

    ev_lines = [f"- Historical match ({e.retrieval_type}): {e.message_id}" for e in evidence_items]
    ev_sec = "\n".join(ev_lines) if ev_lines else "No relevant historical evidence."

    grp_sec = f"Conversation Type: {message.conversation_type}"
    if features.group_muted:
        grp_sec += " (Group Muted by user)"

    biz_sec = ""
    if message.business_id:
        biz_sec = f"Business ID: {message.business_id}, Verified: {str(features.business_verified).lower()}, Opted Out: {str(features.opted_out).lower()}"

    return LLMContext(
        user_section=user_sec,
        message_section=msg_sec,
        safety_section=safety_sec,
        evidence_section=ev_sec,
        group_section=grp_sec,
        business_section=biz_sec
    )
