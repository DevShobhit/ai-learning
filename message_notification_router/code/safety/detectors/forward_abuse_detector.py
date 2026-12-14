import re
import logging
from safety.detectors.base import BaseDetector, DetectorInput
from graph.state import DetectionResult

logger = logging.getLogger(__name__)

CHAIN_PATTERNS = [r"forward\s+this\s+to", r"share\s+with\s+\d+", r"blessings", r"fwd\s+as\s+received"]
COMPILED_CHAIN = [re.compile(p, re.IGNORECASE) for p in CHAIN_PATTERNS]

class ForwardAbuseDetector(BaseDetector):
    name: str = "forward_abuse_detector"

    async def detect(self, inp: DetectorInput) -> DetectionResult:
        count = inp.forwarded_count
        text = inp.normalized_text

        try:
            has_chain_text = any(p.search(text) for p in COMPILED_CHAIN)
            if count >= 5 and has_chain_text:
                logger.debug(f"[forward_abuse_detector] Forward abuse detected: count={count}")
                return DetectionResult(
                    detector_name=self.name,
                    detected=True,
                    pattern="forward_abuse:chain_letter",
                    strength=0.80,
                    description=f"Forward chain spam detected (forwarded {count} times)"
                )
            elif count >= 7:
                return DetectionResult(
                    detector_name=self.name,
                    detected=True,
                    pattern="forward_abuse:high_count",
                    strength=0.60,
                    description=f"Excessive forwarding detected (forwarded {count} times)"
                )
        except Exception as e:
            logger.warning(f"[forward_abuse_detector] Error during detection: {e}")

        return DetectionResult(detector_name=self.name, detected=False)
