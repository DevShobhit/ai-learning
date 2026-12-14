"""
code/llm/mock_llm.py - Zero-API mock LLM for local testing and debugging.

Drop-in replacement for the real NVIDIA / Groq providers. Returns a LangChain-
compatible Runnable that emits structured JSON decisions without making any
network calls.

Usage - activate via environment variable:
    MOCK_LLM=1 uv run python code/main.py --sample --debug

Usage - programmatic (e.g. in tests):
    from llm.mock_llm import MockLLM, MockMode
    client = MockLLM(mode=MockMode.RULE_BASED)
    result = await client.ainvoke("...prompt...")

Modes
-----
DETERMINISTIC   Always returns the same action/type/confidence (configurable).
                Good for verifying output format and CSV structure.

RULE_BASED      Inspects the prompt for keywords and returns a contextually
                plausible decision. Best for end-to-end flow debugging.

RANDOM          Returns a random valid decision each call. Useful for stress-
                testing the validation and fallback layers.

ALWAYS_ERROR    Raises on every call. Tests the LLMFallbackExhaustedError path
                and the safe-digest fallback in invoke_llm_with_retry.

ALTERNATING     Cycles: success -> error -> success … Tests partial-failure retry
                logic.

Integration with the live pipeline
-----------------------------------
Set the env var MOCK_LLM=1 (any non-empty value) before running main.py.
mock_llm.py patches llm.providers so the graph picks up the mock client
automatically without any graph changes:

    # providers.py calls get_nvidia_client() and get_groq_client()
    # When MOCK_LLM is set, both return a MockLLM instance instead.

The patch is applied by importing activate_mock_providers() in main.py
(already wired in; see cli.py --mock-llm flag).
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Valid vocabulary ──────────────────────────────────────────────────────────

_VALID_ACTIONS = ["notify", "digest", "mute"]

_VALID_TYPES = [
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown",
]

# Action -> plausible types mapping (used in rule-based mode)
_ACTION_TYPE_MAP: dict[str, list[str]] = {
    "notify":  ["personal", "urgent", "event", "payment"],
    "digest":  ["business_update", "promotion", "greeting", "event", "unknown"],
    "mute":    ["spam", "scam", "forward", "promotion"],
}

_REASONS: dict[str, list[str]] = {
    "notify": [
        "Message appears urgent and requires immediate user attention.",
        "Personal message from a known contact; high reply likelihood.",
        "Payment or financial alert detected; notifying immediately.",
        "Time-sensitive event notification from a verified sender.",
    ],
    "digest": [
        "Promotional content from a business; not time-critical.",
        "Greeting message with low engagement history; batching for later.",
        "Business update that can wait for the user's next check-in.",
        "Event information without urgency signals; queued for digest.",
    ],
    "mute": [
        "Repetitive spam pattern detected; suppressing to reduce noise.",
        "High-confidence scam indicators present; protecting user.",
        "User opted out of promotions from this business.",
        "Forwarded chain message with no actionable content.",
    ],
}


# ── Mode enum ─────────────────────────────────────────────────────────────────

class MockMode(str, Enum):
    DETERMINISTIC = "deterministic"
    RULE_BASED    = "rule_based"
    RANDOM        = "random"
    ALWAYS_ERROR  = "always_error"
    ALTERNATING   = "alternating"


# ── Fake message object (mirrors AIMessage from langchain) ────────────────────

class _FakeAIMessage:
    """Minimal stand-in for langchain_core.messages.AIMessage."""

    def __init__(self, content: str) -> None:
        self.content = content
        # Mimic LangChain's response_metadata
        self.response_metadata: dict[str, Any] = {
            "model": "mock-llm",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        self.id = f"mock-{id(self):x}"

    def __str__(self) -> str:
        return self.content

    def __repr__(self) -> str:
        return f"_FakeAIMessage(content={self.content!r})"


# ── Decision builder helpers ──────────────────────────────────────────────────

def _make_decision_json(
    action: str,
    message_type: str,
    reason: str,
    confidence: float,
    evidence_ids: Optional[list[str]] = None,
) -> str:
    """Serialise a routing decision as the JSON string the real LLM would return."""
    return json.dumps(
        {
            "action": action,
            "message_type": message_type,
            "reason": reason,
            "confidence": round(confidence, 4),
            "evidence_message_ids": evidence_ids or [],
        },
        indent=2,
    )


def _rule_based_decision(prompt: str) -> tuple[str, str, float]:
    """
    Derive (action, message_type, confidence) from keyword signals in the prompt.

    Looks at the assembled context sections that invoke_llm_with_retry builds,
    so the mock behaves realistically for known test scenarios.
    """
    p = prompt.lower()

    # Safety signals -> mute
    if any(w in p for w in ["scam", "phishing", "injection", "impersonation", "safety level: 0"]):
        return "mute", "scam", 0.90

    # Spam / repetition
    if any(w in p for w in ["spam", "repetition", "forwarded_count: 5", "forward"]):
        return "mute", "spam", 0.85

    # Urgent / payment
    if any(w in p for w in ["urgent", "immediately", "asap", "emergency"]):
        return "notify", "urgent", 0.87
    if any(w in p for w in ["payment", "invoice", "transaction", "otp", "one-time"]):
        return "notify", "payment", 0.83

    # Personal direct message
    if "conversation type: personal" in p and "business" not in p:
        return "notify", "personal", 0.80

    # Group muted
    if "group muted" in p or "muted by user" in p:
        return "digest", "event", 0.78

    # Business promotional
    if any(w in p for w in ["opted out", "promotion", "offer", "discount", "deal"]):
        return "mute", "promotion", 0.82

    # Business update with recent order
    if "has_recent_order: true" in p or "recent order" in p:
        return "notify", "business_update", 0.80

    # Quiet hours / DND
    if "quiet hours active: true" in p or "dnd" in p:
        return "digest", "unknown", 0.77

    # Default
    return "digest", "unknown", 0.75


# ── Core mock class ───────────────────────────────────────────────────────────

class MockLLM:
    """
    LangChain-compatible async Runnable that returns structured routing decisions
    without making any API calls.

    Implements the same interface as ChatNVIDIA / ChatGroq:
        result = await client.ainvoke(prompt_text)
        content = result.content  # JSON string
    """

    def __init__(
        self,
        mode: MockMode = MockMode.RULE_BASED,
        # DETERMINISTIC mode overrides
        fixed_action: str = "digest",
        fixed_type: str = "unknown",
        fixed_confidence: float = 0.80,
        # ALTERNATING mode state
        _call_count: int = 0,
        # Optional latency simulation (seconds)
        latency: float = 0.0,
        # Optional call log for test assertions
        record_calls: bool = False,
    ) -> None:
        self.mode = MockMode(mode)
        self.fixed_action = fixed_action
        self.fixed_type = fixed_type
        self.fixed_confidence = fixed_confidence
        self._call_count = _call_count
        self.latency = latency
        self.record_calls = record_calls
        self.call_log: list[dict[str, Any]] = []

        logger.info(
            "[mock_llm] MockLLM initialised - mode=%s fixed_action=%s latency=%.2fs",
            self.mode.value,
            self.fixed_action,
            self.latency,
        )

    # ── Public async interface (matches LangChain Runnable) ───────────────────

    async def ainvoke(
        self,
        prompt: str | list | dict,
        config: Optional[dict] = None,
        **kwargs: Any,
    ) -> _FakeAIMessage:
        """Async invoke - drop-in for ChatNVIDIA.ainvoke / ChatGroq.ainvoke."""
        import asyncio

        self._call_count += 1
        call_n = self._call_count

        # Optional simulated latency
        if self.latency > 0:
            await asyncio.sleep(self.latency)

        prompt_str = self._coerce_prompt(prompt)
        logger.debug(
            "[mock_llm] ainvoke call #%d mode=%s prompt_len=%d",
            call_n,
            self.mode.value,
            len(prompt_str),
        )

        content = self._generate(prompt_str, call_n)

        if self.record_calls:
            self.call_log.append(
                {"call": call_n, "prompt_len": len(prompt_str), "response": content}
            )

        logger.debug("[mock_llm] call #%d -> %s", call_n, content[:120])
        return _FakeAIMessage(content=content)

    def invoke(self, prompt: str | list | dict, **kwargs: Any) -> _FakeAIMessage:
        """Sync invoke for compatibility (runs event loop if needed)."""
        import asyncio

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Inside an existing async context - caller must use ainvoke
                raise RuntimeError(
                    "MockLLM.invoke() called from a running event loop. "
                    "Use await client.ainvoke() instead."
                )
            return loop.run_until_complete(self.ainvoke(prompt, **kwargs))
        except RuntimeError as exc:
            if "no current event loop" in str(exc).lower():
                return asyncio.run(self.ainvoke(prompt, **kwargs))
            raise

    # ── Structured output interface (for .with_structured_output()) ───────────

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "_StructuredMockLLM":
        """
        Return a wrapper that parses the mock JSON response and returns a
        Pydantic model instance instead of a raw AIMessage.

        Compatible with:
            chain = llm.with_structured_output(LLMDecision)
            decision = await chain.ainvoke(prompt)
        """
        return _StructuredMockLLM(base=self, schema=schema)

    # ── Internal generation logic ─────────────────────────────────────────────

    def _generate(self, prompt: str, call_n: int) -> str:
        """Dispatch to the appropriate mode handler."""
        if self.mode == MockMode.DETERMINISTIC:
            return self._gen_deterministic()

        if self.mode == MockMode.RULE_BASED:
            return self._gen_rule_based(prompt)

        if self.mode == MockMode.RANDOM:
            return self._gen_random()

        if self.mode == MockMode.ALWAYS_ERROR:
            raise RuntimeError(
                "[mock_llm] Simulated LLM error (ALWAYS_ERROR mode). "
                "This tests the LLMFallbackExhaustedError path."
            )

        if self.mode == MockMode.ALTERNATING:
            # Even calls succeed, odd calls raise
            if call_n % 2 == 0:
                return self._gen_rule_based(prompt)
            raise RuntimeError(
                f"[mock_llm] Simulated transient error on call #{call_n} (ALTERNATING mode)."
            )

        # Unreachable, but safe default
        return self._gen_deterministic()

    def _gen_deterministic(self) -> str:
        action = self.fixed_action
        msg_type = self.fixed_type
        reason = _REASONS.get(action, _REASONS["digest"])[0]
        return _make_decision_json(action, msg_type, reason, self.fixed_confidence)

    def _gen_rule_based(self, prompt: str) -> str:
        action, msg_type, confidence = _rule_based_decision(prompt)
        reasons = _REASONS.get(action, _REASONS["digest"])
        reason = reasons[hash(prompt) % len(reasons)]
        return _make_decision_json(action, msg_type, reason, confidence)

    def _gen_random(self) -> str:
        action = random.choice(_VALID_ACTIONS)
        msg_type = random.choice(_ACTION_TYPE_MAP[action])
        reason = random.choice(_REASONS[action])
        confidence = round(random.uniform(0.75, 0.92), 4)
        return _make_decision_json(action, msg_type, reason, confidence)

    @staticmethod
    def _coerce_prompt(prompt: str | list | dict) -> str:
        """Flatten whatever LangChain passes as a prompt into a plain string."""
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            # LangChain message list: [HumanMessage(...), ...]
            parts: list[str] = []
            for item in prompt:
                if hasattr(item, "content"):
                    parts.append(str(item.content))
                elif isinstance(item, dict):
                    parts.append(str(item.get("content", item)))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        if isinstance(prompt, dict):
            return json.dumps(prompt)
        return str(prompt)


# ── Structured output wrapper ─────────────────────────────────────────────────

class _StructuredMockLLM:
    """
    Wraps MockLLM to parse the JSON response directly into a Pydantic schema.

    Returned by MockLLM.with_structured_output(SomeModel).
    """

    def __init__(self, base: MockLLM, schema: Any) -> None:
        self._base = base
        self._schema = schema

    async def ainvoke(self, prompt: str | list | dict, **kwargs: Any) -> Any:
        msg = await self._base.ainvoke(prompt, **kwargs)
        try:
            data = json.loads(msg.content)
            return self._schema(**data)
        except Exception as exc:
            logger.warning(
                "[mock_llm] _StructuredMockLLM: failed to parse into %s: %s",
                getattr(self._schema, "__name__", self._schema),
                exc,
            )
            # Return a safe default instance if the schema supports it
            try:
                return self._schema(
                    action="digest",
                    message_type="unknown",
                    reason="Mock parse fallback.",
                    confidence=0.75,
                    evidence_message_ids=[],
                )
            except Exception:
                raise


# ── Provider patch ────────────────────────────────────────────────────────────

def activate_mock_providers(
    mode: MockMode = MockMode.RULE_BASED,
    latency: float = 0.0,
    record_calls: bool = False,
    **kwargs: Any,
) -> MockLLM:
    """
    Monkey-patch llm.providers so that get_nvidia_client() and get_groq_client()
    both return a shared MockLLM instance. Call this once at startup when
    MOCK_LLM=1 or --mock-llm is set.

    Returns the MockLLM instance so callers can inspect call_log in tests.

    Example:
        mock = activate_mock_providers(mode=MockMode.RULE_BASED)
        # run pipeline...
        print(mock.call_log)
    """
    import llm.providers as providers_module
    import llm.fallback_middleware as fallback_module

    instance = MockLLM(mode=mode, latency=latency, record_calls=record_calls, **kwargs)

    async def _mock_nvidia(model_name: str, settings: Any) -> MockLLM:
        logger.debug("[mock_llm] get_nvidia_client() -> MockLLM(%s)", mode.value)
        return instance

    async def _mock_groq(model_name: str, settings: Any) -> MockLLM:
        logger.debug("[mock_llm] get_groq_client() -> MockLLM(%s)", mode.value)
        return instance

    providers_module.get_nvidia_client = _mock_nvidia
    providers_module.get_groq_client = _mock_groq

    logger.info(
        "[mock_llm] Provider patch active - all LLM calls routed to MockLLM(mode=%s)",
        mode.value,
    )
    return instance


# ── Convenience factory ───────────────────────────────────────────────────────

def get_mock_client(
    mode: str | MockMode = MockMode.RULE_BASED,
    **kwargs: Any,
) -> MockLLM:
    """
    Factory for one-off mock clients, e.g. in unit tests:

        client = get_mock_client("deterministic", fixed_action="notify")
        result = await client.ainvoke("test prompt")
        assert result.content  # valid JSON
    """
    return MockLLM(mode=MockMode(mode), **kwargs)


# ── Auto-activation from env var ──────────────────────────────────────────────

def maybe_activate_from_env() -> Optional[MockLLM]:
    """
    Called at import time in main.py. If MOCK_LLM env var is set to a non-empty
    value, activates the mock provider and returns the MockLLM instance.

    MOCK_LLM=1                     -> RULE_BASED mode
    MOCK_LLM=deterministic         -> DETERMINISTIC mode
    MOCK_LLM=random                -> RANDOM mode
    MOCK_LLM=always_error          -> ALWAYS_ERROR mode (tests fallback path)
    MOCK_LLM=alternating           -> ALTERNATING mode (tests retry logic)
    """
    raw = os.environ.get("MOCK_LLM", "").strip()
    if not raw:
        return None

    # Normalise: "1" / "true" / "yes" -> rule_based
    if raw.lower() in ("1", "true", "yes", "on"):
        mode = MockMode.RULE_BASED
    else:
        try:
            mode = MockMode(raw.lower())
        except ValueError:
            logger.warning(
                "[mock_llm] Unknown MOCK_LLM value '%s'; defaulting to rule_based. "
                "Valid values: %s",
                raw,
                [m.value for m in MockMode],
            )
            mode = MockMode.RULE_BASED

    latency = float(os.environ.get("MOCK_LLM_LATENCY", "0"))
    record = os.environ.get("MOCK_LLM_RECORD", "").strip().lower() in ("1", "true", "yes")

    return activate_mock_providers(mode=mode, latency=latency, record_calls=record)
