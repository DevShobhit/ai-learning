import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import config
from graph import run_pipeline
from models import ClaimState, OutputRow
from utils import (
    load_evidence_requirements,
    load_user_history,
    read_csv,
    resolve_image_paths,
)
from evaluation.evaluator import OperationalAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Comparison fields (what we evaluate against expected)
# ------------------------------------------------------------------
COMPARE_FIELDS = [
    "claim_status",
    "issue_type",
    "object_part",
    "evidence_standard_met",
    "severity",
    "risk_flags",
    "valid_image",
]


@dataclass
class ClaimEvaluation:
    """Evaluation result for a single claim."""
    user_id: str
    match: bool
    field_results: Dict[str, bool] = field(default_factory=dict)
    field_details: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class EvalReport:
    """Aggregated evaluation report."""
    total_claims: int = 0
    matched_claims: int = 0
    field_accuracies: Dict[str, float] = field(default_factory=dict)
    claim_evals: List[ClaimEvaluation] = field(default_factory=list)
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    error_count: int = 0
    warning_count: int = 0


class Evaluator:
    """Runs the pipeline on sample claims and evaluates against expected outputs."""

    def __init__(self) -> None:
        self.user_history = load_user_history(config.USER_HISTORY)
        self.evidence_requirements = load_evidence_requirements(config.EVIDENCE_REQUIREMENTS)
        self.sample_claims = read_csv(config.SAMPLE_CLAIMS)

    def build_state(self, row: Dict[str, str]) -> ClaimState:
        return ClaimState(
            user_id=row["user_id"],
            raw_image_paths=row["image_paths"],
            user_claim=row["user_claim"],
            claim_object=row["claim_object"],
            image_paths=resolve_image_paths(row["image_paths"]),
            user_history=self.user_history.get(row["user_id"], {}),
            evidence_requirements=self.evidence_requirements,
        )

    def evaluate_single(self, row: Dict[str, str]) -> ClaimEvaluation:
        """Run pipeline on one claim and compare against expected values."""
        expected = {k: row.get(k, "") for k in COMPARE_FIELDS}
        user_id = row["user_id"]

        start = time.perf_counter()
        try:
            state = self.build_state(row)
            result = run_pipeline(state)
            latency_ms = (time.perf_counter() - start) * 1000
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return ClaimEvaluation(
                user_id=user_id,
                match=False,
                errors=[str(e)],
                latency_ms=latency_ms,
            )

        out = result.output_row
        if out is None:
            return ClaimEvaluation(
                user_id=user_id,
                match=False,
                errors=["No output row produced"],
                latency_ms=latency_ms,
            )

        field_results = {}
        field_details = {}
        all_match = True

        for fld in COMPARE_FIELDS:
            got = str(getattr(out, fld, "")).strip().lower()
            exp = str(expected.get(fld, "")).strip().lower()
            match = got == exp
            field_results[fld] = match
            field_details[fld] = (got, exp)
            if not match:
                all_match = False

        error_msgs = []
        if result.errors:
            blocking = [e for e in result.errors if e.severity in ("error", "critical")]
            error_msgs = [f"[{e.severity}] {e.node}: {e.message[:100]}" for e in blocking]

        return ClaimEvaluation(
            user_id=user_id,
            match=all_match,
            field_results=field_results,
            field_details=field_details,
            errors=error_msgs,
            latency_ms=latency_ms,
        )

    def run_evaluation(self) -> Tuple[EvalReport, OperationalAnalyzer]:
        """Evaluate all sample claims and produce a report."""
        report = EvalReport()
        report.total_claims = len(self.sample_claims)

        analyzer = OperationalAnalyzer()

        field_correct: Dict[str, int] = {f: 0 for f in COMPARE_FIELDS}

        print(f"\nEvaluating {report.total_claims} sample claims...\n")
        print(f"{'Idx':<5} {'User ID':<14} {'Match':<8} {'Latency':<12} Status")
        print(f"{'-'*5} {'-'*14} {'-'*8} {'-'*12} {'-'*30}")

        for i, row in enumerate(self.sample_claims):
            eval_result = self.evaluate_single(row)
            report.claim_evals.append(eval_result)
            report.total_latency_ms += eval_result.latency_ms

            # Record operational metrics
            image_count = len([p for p in row["image_paths"].split(";") if p.strip()])
            analyzer.record_claim(eval_result.latency_ms, image_count)

            status = "OK" if eval_result.match else "MISMATCH"
            if eval_result.errors:
                status = f"ERROR ({len(eval_result.errors)})"
                for _ in eval_result.errors:
                    analyzer.record_error("pipeline")

            match_str = "YES" if eval_result.match else "NO"
            print(
                f"{i:<5} {eval_result.user_id:<14} {match_str:<8} "
                f"{eval_result.latency_ms:>7.0f}ms   {status}"
            )

            if eval_result.match:
                report.matched_claims += 1

            for fld, matched in eval_result.field_results.items():
                if matched:
                    field_correct[fld] += 1

            report.error_count += len(eval_result.errors)
            if not eval_result.match:
                for fld, (got, exp) in eval_result.field_details.items():
                    if not eval_result.field_results[fld]:
                        print(f"       {fld}: GOT={got}  EXP={exp}")

        # Aggregate field accuracies
        for fld in COMPARE_FIELDS:
            report.field_accuracies[fld] = (
                field_correct[fld] / report.total_claims if report.total_claims > 0 else 0.0
            )

        report.avg_latency_ms = (
            report.total_latency_ms / report.total_claims if report.total_claims > 0 else 0.0
        )

        return report, analyzer


def print_report(report: EvalReport) -> None:
    """Print a formatted evaluation report."""
    overall_acc = report.matched_claims / report.total_claims if report.total_claims > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"  EVALUATION REPORT")
    print(f"{'='*60}")
    print(f"  Overall Accuracy:    {report.matched_claims}/{report.total_claims} ({overall_acc:.1%})")
    print(f"  Total Latency:       {report.total_latency_ms:.0f}ms")
    print(f"  Avg Latency/Claim:   {report.avg_latency_ms:.0f}ms")
    print(f"  Blocking Errors:     {report.error_count}")
    print(f"\n  Field-level Accuracy:")
    print(f"  {'Field':<30} {'Accuracy':<12} Correct/Total")
    print(f"  {'-'*30} {'-'*12} {'-'*15}")
    for fld, acc in sorted(report.field_accuracies.items()):
        correct = int(acc * report.total_claims)
        print(f"  {fld:<30} {acc:<12.1%} {correct}/{report.total_claims}")
    print(f"{'='*60}\n")


def save_report(report: EvalReport, path: str) -> None:
    """Save the evaluation report as JSON."""
    data = {
        "overall_accuracy": report.matched_claims / report.total_claims if report.total_claims > 0 else 0.0,
        "total_claims": report.total_claims,
        "matched_claims": report.matched_claims,
        "field_accuracies": report.field_accuracies,
        "avg_latency_ms": report.avg_latency_ms,
        "total_latency_ms": report.total_latency_ms,
        "error_count": report.error_count,
        "claim_details": [
            {
                "user_id": ce.user_id,
                "match": ce.match,
                "latency_ms": ce.latency_ms,
                "field_results": ce.field_results,
                "field_details": {k: {"got": v[0], "expected": v[1]} for k, v in ce.field_details.items()},
                "errors": ce.errors,
            }
            for ce in report.claim_evals
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Report saved to {path}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate claim verification system on sample_claims.csv")
    parser.add_argument("--output", "-o", default="evaluation_report.json", help="Output JSON report path")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    if args.debug:
        config.DEBUG_MODE = True

    if not config.NVIDIA_API_KEY:
        print("Error: NVIDIA_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    evaluator = Evaluator()
    report, analyzer = evaluator.run_evaluation()
    print_report(report)
    save_report(report, args.output)

    # Operational analysis
    analyzer.print_summary()
    analyzer.save_report("operational_report.json")


if __name__ == "__main__":
    main()
