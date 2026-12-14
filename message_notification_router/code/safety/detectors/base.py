from abc import ABC, abstractmethod
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from graph.state import DetectionResult

class DetectorInput(BaseModel):
    message_text: str
    normalized_text: str
    forwarded_count: int = 0
    business_context: Optional[Dict[str, Any]] = None
    sender_history_count: int = 0

class BaseDetector(ABC):
    name: str = "base_detector"

    @abstractmethod
    async def detect(self, inp: DetectorInput) -> DetectionResult:
        """Run detection logic. Must not raise - catch internally and return detected=False on error."""
        pass
