import re
import logging
from safety.detectors.base import BaseDetector, DetectorInput
from graph.state import DetectionResult

logger = logging.getLogger(__name__)

PHISHING_PATTERNS_V1 = [
    r"reply\s+with\s+(the\s+)?(\d+\s+digit\s+)?(login\s+code|otp|verification\s+code)",
    r"send\s+(the\s+)?otp",
    r"enter\s+(your\s+)?(\d+\s+digit\s+)?code",
    r"share\s+(your\s+)?(password|login|credentials)",
    r"verify\s+now\s+at\s+https?://[^\s]+"
]

COMPILED_PHISHING = [re.compile(p, re.IGNORECASE) for p in PHISHING_PATTERNS_V1]

class PhishingDetector(BaseDetector):
    name: str = "phishing_detector"

    async def detect(self, inp: DetectorInput) -> DetectionResult:
        text = inp.normalized_text
        if not text:
            return DetectionResult(detector_name=self.name, detected=False)

        try:
            for pattern, raw_p in zip(COMPILED_PHISHING, PHISHING_PATTERNS_V1):
                match = pattern.search(text)
                if match:
                    matched_str = match.group(0)
                    logger.debug(f"[phishing_detector] Phishing pattern detected: {matched_str}")
                    return DetectionResult(
                        detector_name=self.name,
                        detected=True,
                        pattern=f"phishing:{matched_str}",
                        strength=0.90,
                        description=f"Credential/OTP phishing request detected: '{matched_str}'"
                    )
        except Exception as e:
            logger.warning(f"[phishing_detector] Error during detection: {e}")

        return DetectionResult(detector_name=self.name, detected=False)
