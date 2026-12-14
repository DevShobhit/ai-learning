import re
import logging
from safety.detectors.base import BaseDetector, DetectorInput
from graph.state import DetectionResult

logger = logging.getLogger(__name__)

URGENCY_PATTERNS = [r"pay.*immediately", r"penalty.*tonight", r"blocked.*access", r"suspended.*2 hours", r"account.*blocked"]
THREAT_PATTERNS = [r"pay", r"scan.*qr", r"access", r"penalty", r"fine"]

COMPILED_URGENCY = [re.compile(p, re.IGNORECASE) for p in URGENCY_PATTERNS]
COMPILED_THREAT = [re.compile(p, re.IGNORECASE) for p in THREAT_PATTERNS]

class PressureDetector(BaseDetector):
    name: str = "pressure_detector"

    async def detect(self, inp: DetectorInput) -> DetectionResult:
        text = inp.normalized_text
        if not text:
            return DetectionResult(detector_name=self.name, detected=False)

        try:
            has_urgency = any(p.search(text) for p in COMPILED_URGENCY)
            has_threat = any(p.search(text) for p in COMPILED_THREAT)

            if has_urgency and has_threat:
                logger.debug(f"[pressure_detector] Urgency + payment pressure detected")
                return DetectionResult(
                    detector_name=self.name,
                    detected=True,
                    pattern="payment_pressure:urgency_plus_threat",
                    strength=0.85,
                    description="Coercive payment pressure / urgent penalty demand detected"
                )
        except Exception as e:
            logger.warning(f"[pressure_detector] Error during detection: {e}")

        return DetectionResult(detector_name=self.name, detected=False)
