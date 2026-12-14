import logging
from safety.detectors.base import BaseDetector, DetectorInput
from graph.state import DetectionResult

logger = logging.getLogger(__name__)

KNOWN_BRANDS_V1 = [
    "amazon", "flipkart", "myntra", "swiggy", "zomato",
    "chase", "hsbc", "sbi", "hdfc", "icici",
    "phonepe", "paytm", "razorpay", "googlepay",
    "uber", "ola", "airtel", "jio", "paypal"
]

IMPERSONATION_SUFFIXES = ["support", "secure", "verify", "alert", "desk", "service", "help", "care", "delivery"]

class ImpersonationDetector(BaseDetector):
    name: str = "impersonation_detector"

    async def detect(self, inp: DetectorInput) -> DetectionResult:
        ctx = inp.business_context
        if not ctx:
            return DetectionResult(detector_name=self.name, detected=False)

        try:
            b_name = str(ctx.get("display_name", "")).lower()
            verified = str(ctx.get("verified", "0")).lower() in ("1", "true", "yes")
            official = str(ctx.get("official_domain", "")).strip().lower()
            used = str(ctx.get("domain_used_by_sender", "")).strip().lower()
            domain_match = bool(official) and official == used

            if verified:
                return DetectionResult(detector_name=self.name, detected=False)

            # Check unverified account brand matching
            for brand in KNOWN_BRANDS_V1:
                if brand in b_name:
                    has_suspicious_suffix = any(suffix in b_name for suffix in IMPERSONATION_SUFFIXES)
                    if has_suspicious_suffix or not domain_match:
                        logger.debug(f"[impersonation_detector] Unverified business '{b_name}' impersonating brand '{brand}'")
                        return DetectionResult(
                            detector_name=self.name,
                            detected=True,
                            pattern=f"brand_impersonation:{brand}",
                            strength=0.92,
                            description=f"Unverified account using brand '{brand}' in name"
                        )
        except Exception as e:
            logger.warning(f"[impersonation_detector] Error during detection: {e}")

        return DetectionResult(detector_name=self.name, detected=False)
