"""Operational analysis and cost estimation for the claim verification pipeline.

Provides token/cost projections, latency profiling, and pipeline health
metrics based on actual evaluation runs.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import config

# ------------------------------------------------------------------
# Cost / token estimation constants (NVIDIA API pricing)
# ------------------------------------------------------------------
# Approximate pricing per 1M tokens (USD) — update as pricing changes
TEXT_INPUT_COST_PER_1M = 0.20  # Llama 3.3 70B input
TEXT_OUTPUT_COST_PER_1M = 0.60  # Llama 3.3 70B output
VISION_INPUT_COST_PER_1M = 0.25  # Llama 3.2 11B vision input (image tokens)
VISION_OUTPUT_COST_PER_1M = 0.25  # Llama 3.2 11B vision output

# Average token estimates per pipeline stage (based on prompt lengths)
AVG_TEXT_INPUT_TOKENS = {
    "parse_claim": 800,
    "merger": 2500,
    "risk": 1500,
}
AVG_TEXT_OUTPUT_TOKENS = {
    "parse_claim": 200,
    "merger": 600,
    "risk": 150,
}
AVG_VISION_INPUT_TOKENS_PER_IMAGE = 1200  # image + prompt
AVG_VISION_OUTPUT_TOKENS = 350

# Pipeline configuration
VLM_DELAY_BETWEEN_IMAGES = float(getattr(config, "VLM_DELAY", 1.0))


@dataclass
class StageLatency:
    """Latency measurement for a single pipeline stage."""

    name: str
    total_ms: float = 0.0
    call_count: int = 0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.call_count if self.call_count > 0 else 0.0


@dataclass
class CostEstimate:
    """Estimated API cost breakdown."""

    text_input_tokens: int = 0
    text_output_tokens: int = 0
    vision_input_tokens: int = 0
    vision_output_tokens: int = 0
    text_cost_usd: float = 0.0
    vision_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


@dataclass
class PipelineHealth:
    """Health metrics from evaluation runs."""

    total_runs: int = 0
    successful_runs: int = 0
    blocked_runs: int = 0
    error_runs: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    image_analysis_success_rate: float = 0.0
    claim_parse_success_rate: float = 0.0
    merger_success_rate: float = 0.0
    risk_success_rate: float = 0.0
    cache_hit_rate: float = 0.0
    images_per_claim_avg: float = 0.0


class OperationalAnalyzer:
    """Analyzes pipeline performance and estimates operational costs."""

    def __init__(self) -> None:
        self.claim_count = 0
        self.image_count = 0
        self.text_llm_calls = 0
        self.vision_llm_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.errors_by_stage: Dict[str, int] = {}
        self.latencies_by_stage: Dict[str, List[float]] = {}
        self.claim_latencies: List[float] = []

    def record_claim(self, claim_latency_ms: float, image_count: int) -> None:
        self.claim_count += 1
        self.image_count += image_count
        self.claim_latencies.append(claim_latency_ms)

    def record_text_llm_call(self, stage: str, latency_ms: float) -> None:
        self.text_llm_calls += 1
        self.latencies_by_stage.setdefault(stage, []).append(latency_ms)

    def record_vision_llm_call(
        self, latency_ms: float, cache_hit: bool = False
    ) -> None:
        if cache_hit:
            self.cache_hits += 1
        else:
            self.vision_llm_calls += 1
            self.cache_misses += 1

    def record_error(self, stage: str) -> None:
        self.errors_by_stage[stage] = self.errors_by_stage.get(stage, 0) + 1

    # ------------------------------------------------------------------
    # Cost estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_text_vision_costs(
        text_input_tokens: int,
        text_output_tokens: int,
        vision_input_tokens: int,
        vision_output_tokens: int,
    ) -> tuple:
        """Compute text and vision costs from token counts."""
        text_cost = (
            text_input_tokens / 1_000_000 * TEXT_INPUT_COST_PER_1M
            + text_output_tokens / 1_000_000 * TEXT_OUTPUT_COST_PER_1M
        )
        vision_cost = (
            vision_input_tokens / 1_000_000 * VISION_INPUT_COST_PER_1M
            + vision_output_tokens / 1_000_000 * VISION_OUTPUT_COST_PER_1M
        )
        return text_cost, vision_cost

    def estimate_cost(self, sample_size: Optional[int] = None) -> CostEstimate:
        """Estimate API cost based on pipeline structure.

        Uses average token counts per stage multiplied by the number of
        claims processed. Actual costs depend on prompt length and image
        resolution.
        """
        n = sample_size or self.claim_count
        if n == 0:
            return CostEstimate()

        est = CostEstimate()

        # Text LLM calls: parse_claim, merger, risk per claim
        for stage, in_tokens in AVG_TEXT_INPUT_TOKENS.items():
            est.text_input_tokens += in_tokens * n
        for stage, out_tokens in AVG_TEXT_OUTPUT_TOKENS.items():
            est.text_output_tokens += out_tokens * n

        # Vision LLM calls: one per image
        est.vision_input_tokens = AVG_VISION_INPUT_TOKENS_PER_IMAGE * self.image_count
        est.vision_output_tokens = AVG_VISION_OUTPUT_TOKENS * self.image_count

        est.text_cost_usd, est.vision_cost_usd = self._compute_text_vision_costs(
            est.text_input_tokens,
            est.text_output_tokens,
            est.vision_input_tokens,
            est.vision_output_tokens,
        )
        est.total_cost_usd = est.text_cost_usd + est.vision_cost_usd

        return est

    def estimate_full_dataset_cost(self, claims_csv_path: str) -> CostEstimate:
        """Project cost for running the full claims.csv based on sample metrics."""
        import csv as csv_mod

        with open(claims_csv_path, "r", encoding="utf-8") as f:
            reader = csv_mod.DictReader(f)
            rows = list(reader)

        total_claims = len(rows)
        total_images = 0
        for row in rows:
            paths = row.get("image_paths", "")
            total_images += len([p for p in paths.split(";") if p.strip()])

        # Scale from sample
        if self.claim_count == 0:
            return CostEstimate()

        scale_factor = total_claims / self.claim_count
        avg_images_per_claim = self.image_count / self.claim_count
        projected_images = total_images

        est = CostEstimate()

        # Text costs scale with claim count
        for stage, in_tokens in AVG_TEXT_INPUT_TOKENS.items():
            est.text_input_tokens += in_tokens * total_claims
        for stage, out_tokens in AVG_TEXT_OUTPUT_TOKENS.items():
            est.text_output_tokens += out_tokens * total_claims

        # Vision costs scale with image count
        est.vision_input_tokens = AVG_VISION_INPUT_TOKENS_PER_IMAGE * projected_images
        est.vision_output_tokens = AVG_VISION_OUTPUT_TOKENS * projected_images

        est.text_cost_usd, est.vision_cost_usd = self._compute_text_vision_costs(
            est.text_input_tokens,
            est.text_output_tokens,
            est.vision_input_tokens,
            est.vision_output_tokens,
        )
        est.total_cost_usd = est.text_cost_usd + est.vision_cost_usd

        return est

    # ------------------------------------------------------------------
    # Latency estimation
    # ------------------------------------------------------------------

    def estimate_latency_per_claim(self) -> float:
        """Estimate average latency per claim in milliseconds.

        Includes: 3 text LLM calls + N image VLM calls + delays.
        """
        text_latency = sum(
            sum(times) / len(times) * 3  # parse_claim, merger, risk
            for times in self.latencies_by_stage.values()
            if times
        ) / max(len(self.latencies_by_stage), 1)

        avg_images = self.image_count / max(self.claim_count, 1)
        vision_latency = avg_images * 3000  # ~3s per VLM call
        delay_latency = max(0, avg_images - 1) * VLM_DELAY_BETWEEN_IMAGES * 1000

        return text_latency + vision_latency + delay_latency

    def estimate_full_dataset_latency(self, claims_csv_path: str) -> float:
        """Project total latency for full dataset in seconds."""
        import csv as csv_mod

        with open(claims_csv_path, "r", encoding="utf-8") as f:
            reader = csv_mod.DictReader(f)
            rows = list(reader)

        avg_per_claim = self.estimate_latency_per_claim()
        return (avg_per_claim * len(rows)) / 1000  # convert to seconds

    # ------------------------------------------------------------------
    # Health metrics
    # ------------------------------------------------------------------

    def compute_health(self) -> PipelineHealth:
        health = PipelineHealth()
        health.total_runs = self.claim_count
        health.avg_latency_ms = (
            sum(self.claim_latencies) / len(self.claim_latencies)
            if self.claim_latencies
            else 0.0
        )

        sorted_lat = sorted(self.claim_latencies)
        p95_idx = int(len(sorted_lat) * 0.95)
        health.p95_latency_ms = sorted_lat[p95_idx] if sorted_lat else 0.0

        health.cache_hit_rate = (
            self.cache_hits / (self.cache_hits + self.cache_misses)
            if (self.cache_hits + self.cache_misses) > 0
            else 0.0
        )
        health.images_per_claim_avg = (
            self.image_count / self.claim_count if self.claim_count > 0 else 0.0
        )

        return health

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def generate_report(self) -> Dict:
        cost = self.estimate_cost()
        health = self.compute_health()

        return {
            "cost_estimate": {
                "text_input_tokens": cost.text_input_tokens,
                "text_output_tokens": cost.text_output_tokens,
                "vision_input_tokens": cost.vision_input_tokens,
                "vision_output_tokens": cost.vision_output_tokens,
                "text_cost_usd": round(cost.text_cost_usd, 4),
                "vision_cost_usd": round(cost.vision_cost_usd, 4),
                "total_cost_usd": round(cost.total_cost_usd, 4),
            },
            "latency": {
                "avg_per_claim_ms": round(health.avg_latency_ms, 0),
                "p95_per_claim_ms": round(health.p95_latency_ms, 0),
                "estimated_full_dataset_s": round(
                    self.estimate_full_dataset_latency(config.CLAIMS), 2
                ),
            },
            "health": {
                "total_runs": health.total_runs,
                "avg_latency_ms": round(health.avg_latency_ms, 0),
                "p95_latency_ms": round(health.p95_latency_ms, 0),
                "cache_hit_rate": round(health.cache_hit_rate, 3),
                "images_per_claim_avg": round(health.images_per_claim_avg, 1),
            },
            "llm_calls": {
                "text_calls": self.text_llm_calls,
                "vision_calls": self.vision_llm_calls,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            },
            "errors_by_stage": self.errors_by_stage,
        }

    def save_report(self, path: str) -> None:
        report = self.generate_report()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Operational report saved to {path}")

    def print_summary(self) -> None:
        cost = self.estimate_cost()
        health = self.compute_health()

        print(f"\n{'=' * 60}")
        print(f"  OPERATIONAL ANALYSIS")
        print(f"{'=' * 60}")

        print(
            f"\n  --- Cost Estimate (sample: {self.claim_count} claims, {self.image_count} images) ---"
        )
        print(
            f"  Text LLM tokens:    {cost.text_input_tokens:>8,} in / {cost.text_output_tokens:>8,} out"
        )
        print(
            f"  Vision LLM tokens:  {cost.vision_input_tokens:>8,} in / {cost.vision_output_tokens:>8,} out"
        )
        print(f"  Text cost:          ${cost.text_cost_usd:.4f}")
        print(f"  Vision cost:        ${cost.vision_cost_usd:.4f}")
        print(f"  Total cost:         ${cost.total_cost_usd:.4f}")

        print(f"\n  --- Latency ---")
        print(f"  Avg per claim:      {health.avg_latency_ms:.0f}ms")
        print(f"  P95 per claim:      {health.p95_latency_ms:.0f}ms")

        print(f"\n  --- Pipeline Health ---")
        print(f"  Total runs:         {health.total_runs}")
        print(f"  Images/claim (avg): {health.images_per_claim_avg:.1f}")
        print(f"  Cache hit rate:     {health.cache_hit_rate:.1%}")
        print(f"  Text LLM calls:     {self.text_llm_calls}")
        print(f"  Vision LLM calls:   {self.vision_llm_calls}")

        if self.errors_by_stage:
            print(f"\n  --- Errors by Stage ---")
            for stage, count in sorted(self.errors_by_stage.items()):
                print(f"    {stage:<25} {count}")

        print(f"{'=' * 60}\n")
