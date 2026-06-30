import csv
import logging
import sys
from typing import Dict, List

import config
from graph import run_pipeline
from models import ClaimState, OutputRow
from utils import (
    load_evidence_requirements,
    load_user_history,
    read_csv,
    resolve_image_paths,
    write_csv,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

OUTPUT_FIELDS = list(OutputRow.model_fields.keys())


class ClaimProcessor:
    """Orchestrates the full claim verification pipeline.

    Loads reference data (user history, evidence requirements) once,
    then processes each claim through the LangGraph pipeline. Results
    are written incrementally to prevent data loss on crash.
    """

    def __init__(self) -> None:
        self.user_history = load_user_history(config.USER_HISTORY)
        self.evidence_requirements = load_evidence_requirements(config.EVIDENCE_REQUIREMENTS)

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

    @staticmethod
    def build_error_row(row: Dict[str, str], error_msg: str) -> Dict[str, str]:
        return {
            "user_id": row["user_id"],
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": row["claim_object"],
            "evidence_standard_met": "false",
            "evidence_standard_met_reason": f"Processing error: {error_msg[:100]}",
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": "System error during processing.",
            "supporting_image_ids": "none",
            "valid_image": "false",
            "severity": "unknown",
        }

    @staticmethod
    def _print_pipeline_status(result: ClaimState) -> None:
        if not result.errors:
            print("OK")
            return

        blocking = [e for e in result.errors if e.severity in ("error", "critical")]
        warnings = [e for e in result.errors if e.severity == "warning"]

        if blocking:
            print(f"BLOCKED ({len(blocking)} error(s))", end="")
            if warnings:
                print(f" + {len(warnings)} warning(s)", end="")
            print()
            for err in blocking:
                print(f"    [{err.severity}] {err.node}: {err.message[:120]}")
        elif warnings:
            print(f"OK ({len(warnings)} warning(s))")
            for w in warnings:
                print(f"    [warning] {w.node}: {w.message[:120]}")
        else:
            print("OK")

    def process_claims(self, input_csv: str, output_csv: str) -> List[Dict[str, str]]:
        claims = read_csv(input_csv)

        print(f"Processing {len(claims)} claims...")
        output_rows: List[Dict[str, str]] = []
        header_written = False

        for i, row in enumerate(claims):
            print(f"  [{i+1}/{len(claims)}] user={row['user_id']} ...", end=" ", flush=True)
            try:
                state = self.build_state(row)
                result = run_pipeline(state)

                self._print_pipeline_status(result)

                out = (
                    result.output_row.model_dump()
                    if result.output_row
                    else self.build_error_row(row, "No output row produced")
                )
            except Exception as e:
                print(f"ERROR: {e}")
                out = self.build_error_row(row, str(e))

            output_rows.append(out)

            with open(output_csv, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
                if not header_written:
                    writer.writeheader()
                    header_written = True
                writer.writerow(out)

        print(f"\nDone. Wrote {len(output_rows)} rows to {output_csv}")
        return output_rows


def main():
    if not config.NVIDIA_API_KEY:
        print("Error: NVIDIA_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    processor = ClaimProcessor()
    processor.process_claims(config.CLAIMS, config.OUTPUT_CSV)


if __name__ == "__main__":
    main()
