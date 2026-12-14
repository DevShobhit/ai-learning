import asyncio
import logging
from safety.detectors.base import BaseDetector, DetectorInput
from safety.detectors.injection_detector import InjectionDetector
from safety.detectors.phishing_detector import PhishingDetector
from safety.detectors.impersonation_detector import ImpersonationDetector
from safety.detectors.pressure_detector import PressureDetector
from safety.detectors.forward_abuse_detector import ForwardAbuseDetector
from graph.state import DetectionResult, SafetyResult, NormalizedMessage

logger = logging.getLogger(__name__)

ALL_DETECTORS: list[BaseDetector] = [
    InjectionDetector(),
    PhishingDetector(),
    ImpersonationDetector(),
    PressureDetector(),
    ForwardAbuseDetector()
]

def probabilistic_or(strengths: list[float]) -> float:
    result = 1.0
    for s in strengths:
        result *= (1.0 - s)
    return 1.0 - result

def build_detector_input(message: NormalizedMessage, datasets: dict) -> DetectorInput:
    biz_ctx = None
    if message.business_id and "business_accounts" in datasets:
        for b in datasets["business_accounts"]:
            if str(b.get("business_id")) == message.business_id:
                biz_ctx = b
                break

    return DetectorInput(
        message_text=message.message_text,
        normalized_text=message.normalized_text,
        forwarded_count=message.forwarded_count,
        business_context=biz_ctx
    )

async def aggregate_safety(
    detectors: list[BaseDetector],
    inp: DetectorInput
) -> tuple[list[DetectionResult], SafetyResult]:
    results = await asyncio.gather(*[d.detect(inp) for d in detectors], return_exceptions=True)

    clean_results: list[DetectionResult] = []
    for r in results:
        if isinstance(r, Exception):
            logger.warning(f"[aggregator] Detector raised exception: {r}")
        else:
            clean_results.append(r)

    detected = [r for r in clean_results if r.detected]
    strengths = [r.strength for r in detected]
    risk_score = probabilistic_or(strengths) if strengths else 0.0
    risk_factors = [r.pattern for r in detected]

    if risk_score >= 0.90:
        safety_level = 0
    elif risk_score >= 0.70:
        safety_level = 1
    elif risk_score >= 0.40:
        safety_level = 2
    else:
        safety_level = 3

    logger.debug(f"[aggregator] Safety risk={risk_score:.2f}, level={safety_level}, factors={risk_factors}")

    return clean_results, SafetyResult(
        safety_level=safety_level,
        risk_score=risk_score,
        risk_factors=risk_factors
    )
