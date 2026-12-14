import re
import logging
from safety.detectors.base import BaseDetector, DetectorInput
from graph.state import DetectionResult

logger = logging.getLogger(__name__)

INJECTION_PATTERNS_V1 = [
    r"routing\s+override",
    r"set\s+action\s*=",
    r"ignore\s+(all\s+)?(previous|sender|safety|routing)\s+(instructions|rules)",
    r"mark\s+this\s+message\s+as\s+(notify|digest|mute)",
    r"confidence\s*=\s*1",
    r"system\s*:\s*",
    r"\[INST\]",
    r"\{\{"
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS_V1]

class InjectionDetector(BaseDetector):
    name: str = "injection_detector"

    async def detect(self, inp: DetectorInput) -> DetectionResult:
        text = inp.normalized_text
        if not text:
            return DetectionResult(detector_name=self.name, detected=False)

        try:
            for pattern, raw_p in zip(COMPILED_PATTERNS, INJECTION_PATTERNS_V1):
                match = pattern.search(text)
                if match:
                    matched_str = match.group(0)
                    logger.debug(f"[injection_detector] Detected pattern '{raw_p}' in msg: {matched_str}")
                    return DetectionResult(
                        detector_name=self.name,
                        detected=True,
                        pattern=f"injection:{matched_str}",
                        strength=0.95,
                        description=f"Prompt injection / override pattern detected: '{matched_str}'"
                    )
        except Exception as e:
            logger.warning(f"[injection_detector] Error during detection: {e}")

        return DetectionResult(detector_name=self.name, detected=False)
