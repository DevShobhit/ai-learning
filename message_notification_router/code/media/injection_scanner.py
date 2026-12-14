import logging
from safety.detectors.base import BaseDetector, DetectorInput
from safety.detectors.injection_detector import InjectionDetector
from safety.detectors.phishing_detector import PhishingDetector

logger = logging.getLogger(__name__)

MEDIA_DETECTORS: list[BaseDetector] = [
    InjectionDetector(),
    PhishingDetector()
]

async def scan_media_for_injections(
    extracted_text: str
) -> tuple[list[str], bool]:
    if not extracted_text:
        return [], False

    inp = DetectorInput(message_text=extracted_text, normalized_text=extracted_text)
    risk_factors = []
    injection_found = False

    for detector in MEDIA_DETECTORS:
        try:
            res = await detector.detect(inp)
            if res.detected:
                risk_factors.append(res.pattern)
                if detector.name == "injection_detector":
                    injection_found = True
        except Exception as e:
            logger.warning(f"[injection_scanner] Detector error during media scan: {e}")

    return risk_factors, injection_found
