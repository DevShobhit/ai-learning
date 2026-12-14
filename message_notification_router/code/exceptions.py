import logging

class RouterError(Exception):
    """Base exception for all router errors. Carry message_id when available."""
    def __init__(self, message: str, message_id: str | None = None):
        super().__init__(message)
        self.message_id = message_id

class DataLoadError(RouterError):
    """Raised when a CSV file cannot be loaded or fails schema validation."""
    pass

class SafetyDetectorError(RouterError):
    """Raised when a safety detector encounters an unexpected runtime error."""
    pass

class MediaExtractionError(RouterError):
    """Raised when OCR or ASR extraction fails after retries are exhausted."""
    pass

class LLMError(RouterError):
    """Raised when an LLM call fails. Include provider name in message."""
    pass

class LLMFallbackExhaustedError(LLMError):
    """Raised when both primary (NVIDIA) and fallback (Groq) providers fail."""
    pass

class ValidationError(RouterError):
    """Raised when a DecisionRow fails one or more output invariants."""
    pass

class CacheError(RouterError):
    """Raised on cache read/write failures. Must not propagate - log and continue."""
    pass
