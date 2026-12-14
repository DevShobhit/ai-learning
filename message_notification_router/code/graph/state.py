from typing import TypedDict, Literal, Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

# ── Input types ─────────────────────────────────────────────────────────────
class NormalizedMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_id: str
    user_id: str
    conversation_type: Literal["personal", "group", "business"]
    group_id: Optional[str] = None
    business_id: Optional[str] = None
    sender_user_id: Optional[str] = None
    created_at: datetime
    message_text: str
    media_type: Literal["image", "voice", ""] = ""
    media_id: Optional[str] = None
    forwarded_count: int = 0
    normalized_text: str

class DataIndexes(BaseModel):
    conversation_history: Dict[str, List[str]] = Field(default_factory=dict)
    template_index: Dict[str, List[str]] = Field(default_factory=dict)
    sender_history: Dict[str, List[str]] = Field(default_factory=dict)
    media_usage: Dict[str, List[str]] = Field(default_factory=dict)
    business_relationship: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

# ── Safety types ─────────────────────────────────────────────────────────────
class DetectionResult(BaseModel):
    detector_name: str
    detected: bool
    pattern: str = ""
    strength: float = 0.0
    description: str = ""

class SafetyResult(BaseModel):
    safety_level: Literal[0, 1, 2, 3]
    risk_score: float
    risk_factors: List[str] = Field(default_factory=list)

# ── Feature types ─────────────────────────────────────────────────────────────
class PersonalizationProfile(BaseModel):
    user_id: str
    open_rate: float
    dismiss_rate: float
    reply_rate: float
    threshold_shift: float

class FeatureVector(BaseModel):
    open_rate: float = 0.0
    dismiss_rate: float = 0.0
    reply_rate: float = 0.0
    report_rate: float = 0.0
    group_muted: bool = False
    is_group_admin: bool = False
    group_size: int = 0
    business_verified: bool = False
    business_domain_match: bool = False
    business_account_age_days: int = 0
    has_recent_order: bool = False
    opted_out: bool = False
    in_dnd_window: bool = False
    hour_of_day: int = 0
    has_urgency_keyword: bool = False
    has_payment_keyword: bool = False
    forwarded_count: int = 0
    template_match_score: float = 0.0
    reaction_mode: str = "none"
    evidence_count: int = 0
    personalization: Optional[PersonalizationProfile] = None

class RepetitionSpam(BaseModel):
    detected: bool = False
    repetition_count: int = 0
    signal_strength: float = 0.0
    confidence: float = 0.0
    evidence_ids: List[str] = Field(default_factory=list)

# ── Decision types ─────────────────────────────────────────────────────────────
class GateResult(BaseModel):
    gate_name: str
    action: Literal["notify", "digest", "mute"]
    weight: float = 8.0
    reason_hint: str = ""

class LLMContext(BaseModel):
    user_section: str
    message_section: str
    safety_section: str
    evidence_section: str
    group_section: str
    business_section: str

class LLMDecision(BaseModel):
    action: Literal["notify", "digest", "mute"]
    message_type: Literal["personal", "urgent", "event", "payment", "business_update",
                          "promotion", "greeting", "forward", "spam", "scam", "unknown"]
    reason: str
    confidence: float
    evidence_message_ids: List[str] = Field(default_factory=list)

# ── Evidence types ─────────────────────────────────────────────────────────────
class EvidenceItem(BaseModel):
    message_id: str
    retrieval_type: Literal["exact", "fuzzy", "same_media", "same_sender", "same_business"]
    similarity_score: float = 1.0

# ── Output types ─────────────────────────────────────────────────────────────
class DecisionRow(BaseModel):
    message_id: str
    action: Literal["notify", "digest", "mute"]
    message_type: Literal["personal", "urgent", "event", "payment", "business_update",
                          "promotion", "greeting", "forward", "spam", "scam", "unknown"]
    reason: str
    confidence: float
    evidence_message_ids: str

# ── LangGraph State ───────────────────────────────────────────────────────────
class RouterState(TypedDict):
    message: NormalizedMessage
    indexes: DataIndexes
    datasets: Dict[str, Any]

    detection_results: List[DetectionResult]
    safety_result: Optional[SafetyResult]

    features: Optional[FeatureVector]
    repetition_spam: Optional[RepetitionSpam]

    message_type: Optional[str]
    type_confidence: Optional[float]
    gate_result: Optional[GateResult]
    route_path: Optional[Literal["veto", "deterministic", "media", "llm_reserve"]]

    media_extracted: Optional[str]
    manipulation_flags: List[str]
    media_injection_detected: bool

    llm_context: Optional[LLMContext]
    llm_raw_response: Optional[str]
    llm_decision: Optional[LLMDecision]
    llm_cache_hit: bool

    action: Optional[Literal["notify", "digest", "mute"]]
    evidence: List[EvidenceItem]
    confidence: Optional[float]
    reason: Optional[str]

    validation_passed: bool
    fallback_used: bool
    fallback_reason: Optional[str]

    processing_path: Optional[str]
    node_trace: List[str]
