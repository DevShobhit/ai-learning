import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
from typing import Dict, List, Optional

import config
from cache import ImageAnalysisCache
from graph import run_pipeline
from models import ClaimState
from utils import (
    load_evidence_requirements,
    load_user_history,
    read_csv,
    resolve_image_paths,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

SAMPLE_FIELDS = [
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


class ClaimCLI:
    """Interactive CLI for exploring and debugging claim verification.

    Supports loading claims by user_id or index, running the pipeline,
    comparing results against expected outputs (for sample claims), and
    toggling cache/debug modes at runtime.
    """

    def __init__(
        self,
        claims: List[dict],
        sample_claims: List[dict],
        user_history: Dict[str, dict],
        evidence_requirements: List[Dict[str, str]],
    ) -> None:
        self.claims = claims
        self.sample_claims = sample_claims
        self.user_history = user_history
        self.evidence_requirements = evidence_requirements
        self.cache = ImageAnalysisCache()

        self.current: Optional[dict] = None
        self.current_source: str = "claims"
        self.result: Optional[ClaimState] = None
        self.expected: Optional[dict] = None

    # ------------------------------------------------------------------
    # State building
    # ------------------------------------------------------------------

    def build_state(self, row: dict) -> ClaimState:
        return ClaimState(
            user_id=row["user_id"],
            raw_image_paths=row["image_paths"],
            user_claim=row["user_claim"],
            claim_object=row["claim_object"],
            image_paths=resolve_image_paths(row["image_paths"]),
            user_history=self.user_history.get(row["user_id"], {}),
            evidence_requirements=self.evidence_requirements,
        )

    # ------------------------------------------------------------------
    # Claim lookup
    # ------------------------------------------------------------------

    def find_claim(self, claims: List[dict], query: str) -> Optional[dict]:
        for row in claims:
            if row["user_id"] == query:
                return row
        try:
            idx = int(query)
            if 0 <= idx < len(claims):
                return claims[idx]
        except ValueError:
            pass
        return None

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    @staticmethod
    def print_claim(row: dict) -> None:
        print(f"\n  Claim: {row['user_id']}")
        print(f"    object:      {row['claim_object']}")
        print(f"    images:      {row['image_paths']}")
        claim_preview = row["user_claim"][:120].replace("\n", " | ")
        print(f"    conversation: {claim_preview}...")

    def print_result(self, state: ClaimState) -> None:
        out = state.output_row
        if out is None:
            print("  No output produced.")
            return

        if state.errors:
            print(f"\n  {'-' * 50}")
            print("  Errors / Warnings:")
            for err in state.errors:
                marker = "W" if err.severity == "warning" else "E"
                print(f"    [{marker}] {err.node}: {err.message[:120]}")
                if err.exception_type:
                    print(f"       type: {err.exception_type}")
            print(f"  {'-' * 50}")

        if config.DEBUG_MODE:
            self._print_debug_info(state)

        print(f"\n  === Result for {out.user_id} ===")
        print(f"    evidence_standard_met:     {out.evidence_standard_met}")
        print(f"    evidence_standard_met_reason: {out.evidence_standard_met_reason}")
        print(f"    risk_flags:                {out.risk_flags}")
        print(f"    issue_type:                {out.issue_type}")
        print(f"    object_part:               {out.object_part}")
        print(f"    claim_status:              {out.claim_status}")
        print(f"    justification:             {out.claim_status_justification}")
        print(f"    supporting_image_ids:      {out.supporting_image_ids}")
        print(f"    valid_image:               {out.valid_image}")
        print(f"    severity:                  {out.severity}")

    def _print_debug_info(self, state: ClaimState) -> None:
        if state.image_analyses:
            print(f"\n  {'-' * 50}")
            print("  Detailed Review (DEBUG):")
            for a in state.image_analyses:
                if a.detailed_review:
                    print(f"    [{a.image_id}] detailed_review ({len(a.detailed_review)} chars):")
                    lines = a.detailed_review.strip().split("\n")
                    for line in lines[:8]:
                        print(f"      {line[:120]}")
                    if len(lines) > 8:
                        print(f"      ... ({len(lines) - 8} more lines)")
                else:
                    print(f"    [{a.image_id}] (no detailed_review stored)")
            print(f"  {'-' * 50}")

        if state.raw_parsed_content:
            print(f"\n  {'-' * 50}")
            print("  Raw VLM Responses (DEBUG):")
            for img_id, raw_text in state.raw_parsed_content.items():
                print(f"    [{img_id}] (unparseable JSON):")
                print(f"      {raw_text[:200]}")
            print(f"  {'-' * 50}")

    def print_comparison(self, result: ClaimState, expected: dict) -> None:
        out = result.output_row
        if out is None:
            print("  No output to compare.")
            return

        print(f"\n  {'=' * 55}")
        print(f"  Comparison: {out.user_id}")
        print(f"  {'=' * 55}")

        compare_fields = [
            ("claim_status", "Claim Status"),
            ("issue_type", "Issue Type"),
            ("object_part", "Object Part"),
            ("evidence_standard_met", "Evidence Met"),
            ("severity", "Severity"),
            ("risk_flags", "Risk Flags"),
            ("valid_image", "Valid Image"),
        ]

        all_match = True
        for field, label in compare_fields:
            got = getattr(out, field, "")
            exp = expected.get(field, "")
            match = str(got).strip().lower() == str(exp).strip().lower()
            if not match:
                all_match = False
                print(f"  {label:25s}  GOT: {got}")
                print(f"  {'':25s}  EXP: {exp}  <<< MISMATCH")
            else:
                print(f"  {label:25s}  {got}  OK")

        print(f"  {'-' * 55}")
        if all_match:
            print("  ALL FIELDS MATCH")
        else:
            print("  SOME FIELDS MISMATCH — review above")
        print(f"  {'=' * 55}")

        got_j = out.claim_status_justification
        exp_j = expected.get("claim_status_justification", "")
        if got_j != exp_j:
            print("\n  Justification comparison:")
            print(f"    GOT: {got_j}")
            print(f"    EXP: {exp_j}")

    # ------------------------------------------------------------------
    # Pipeline execution
    # ------------------------------------------------------------------

    def process_single(self, row: dict) -> ClaimState:
        state = self.build_state(row)
        return run_pipeline(state)

    # ------------------------------------------------------------------
    # Interactive loop
    # ------------------------------------------------------------------

    def run_interactive(self) -> None:
        print("Claim Verification CLI  (type 'help' for commands)")
        print(f"  Cache: {config.CACHE_ENABLED}")
        print(f"  Debug: {config.DEBUG_MODE}")
        print(f"  Loaded {len(self.claims)} test claims, {len(self.sample_claims)} sample claims")

        while True:
            try:
                cmd = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not cmd:
                continue

            parts = cmd.split()
            action = parts[0].lower()

            if action in ("quit", "exit", "q"):
                break

            handler = self._command_handlers().get(action)
            if handler:
                handler(parts)
            else:
                print(f"  Unknown command: {action}")

    def _command_handlers(self):
        return {
            "help": self._cmd_help,
            "h": self._cmd_help,
            "list": self._cmd_list,
            "load": self._cmd_load,
            "sample": self._cmd_sample,
            "run": self._cmd_run,
            "show": self._cmd_show,
            "result": self._cmd_result,
            "debug": self._cmd_debug,
            "cache": self._cmd_cache,
            "clear-cache": self._cmd_clear_cache,
        }

    def _cmd_help(self, _parts: list) -> None:
        print("""
  Commands:
    list                     Show all available claims
    load  <user_id|index>    Load a claim by user_id or row index
    sample <user_id|index>   Load a SAMPLE claim (has expected results)
    run                      Run the pipeline on the loaded claim
    show                     Display loaded claim details
    result                   Show the last pipeline result
    cache [on|off]           Toggle image analysis caching
    debug [on|off]           Toggle debug mode (shows raw VLM content)
    clear-cache              Erase all cached image analyses
    help                     Show this message
    quit                     Exit
""")

    def _cmd_list(self, _parts: list) -> None:
        print(f"\n  {'Idx':<5} {'Source':<8} {'User ID':<14} {'Object':<10} Images")
        print(f"  {'-'*5} {'-'*8} {'-'*14} {'-'*10} {'-'*20}")
        for i, row in enumerate(self.claims):
            img_count = len(row["image_paths"].split(";"))
            print(f"  {i:<5} {'test':<8} {row['user_id']:<14} {row['claim_object']:<10} {img_count} image(s)")
        for i, row in enumerate(self.sample_claims):
            img_count = len(row["image_paths"].split(";"))
            print(f"  {i + len(self.claims):<5} {'sample':<8} {row['user_id']:<14} {row['claim_object']:<10} {img_count} image(s)")

    def _cmd_load(self, parts: list) -> None:
        if len(parts) < 2:
            print("  Usage: load <user_id|index>")
            return
        query = parts[1]
        self.current = self.find_claim(self.claims, query)
        if self.current is None:
            print(f"  No test claim found for: {query}")
            print(f"  Try 'sample {query}' or 'list' to see all claims.")
        else:
            self.current_source = "claims"
            self.expected = None
            self.print_claim(self.current)
            self.result = None

    def _cmd_sample(self, parts: list) -> None:
        if len(parts) < 2:
            print("  Usage: sample <user_id|index>")
            return
        query = parts[1]
        self.current = self.find_claim(self.sample_claims, query)
        if self.current is None:
            print(f"  No sample claim found for: {query}")
            print("  Use 'list' to see all sample claims.")
        else:
            self.current_source = "sample"
            self.expected = {k: self.current.get(k, "") for k in SAMPLE_FIELDS}
            self.print_claim(self.current)
            print("    (sample claim with expected results)")
            self.result = None

    def _cmd_run(self, _parts: list) -> None:
        if self.current is None:
            print("  No claim loaded. Use 'load <user_id|index>' or 'sample <user_id|index>' first.")
            return
        print(f"\n  Running pipeline for {self.current['user_id']} ({self.current_source})...")
        try:
            self.result = self.process_single(self.current)
            self.print_result(self.result)
            if self.current_source == "sample" and self.expected:
                self.print_comparison(self.result, self.expected)
        except Exception as e:
            print(f"  ERROR: {e}")

    def _cmd_show(self, _parts: list) -> None:
        if self.current is None:
            print("  No claim loaded.")
        else:
            self.print_claim(self.current)
            if self.current_source == "sample":
                print("    (sample claim)")

    def _cmd_result(self, _parts: list) -> None:
        if self.result is None:
            print("  No result yet. Load and run a claim first.")
        else:
            self.print_result(self.result)
            if self.expected:
                self.print_comparison(self.result, self.expected)

    def _cmd_debug(self, parts: list) -> None:
        if len(parts) > 1 and parts[1] in ("on", "off"):
            config.DEBUG_MODE = parts[1] == "on"
        else:
            config.DEBUG_MODE = not config.DEBUG_MODE
        print(f"  Debug mode: {config.DEBUG_MODE}")

    def _cmd_cache(self, parts: list) -> None:
        if len(parts) > 1 and parts[1] in ("on", "off"):
            config.CACHE_ENABLED = parts[1] == "on"
        else:
            config.CACHE_ENABLED = not config.CACHE_ENABLED
        print(f"  Caching: {config.CACHE_ENABLED}")

    def _cmd_clear_cache(self, _parts: list) -> None:
        self.cache.clear()
        print("  Cache cleared.")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Interactive claim verification CLI",
    )
    parser.add_argument(
        "--claim", "-c",
        help="Process a single claim (user_id or index) and exit",
    )
    parser.add_argument(
        "--sample", "-s",
        action="store_true",
        help="Load claim from sample_claims.csv (shows expected vs actual comparison)",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable image analysis caching",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (shows raw VLM responses)",
    )
    args = parser.parse_args()

    if args.cache:
        config.CACHE_ENABLED = True
    if args.debug:
        config.DEBUG_MODE = True

    claims = read_csv(config.CLAIMS)
    sample_claims = read_csv(config.SAMPLE_CLAIMS)
    user_history = load_user_history(config.USER_HISTORY)
    evidence_requirements = load_evidence_requirements(config.EVIDENCE_REQUIREMENTS)

    cli = ClaimCLI(claims, sample_claims, user_history, evidence_requirements)

    if args.claim:
        source_csv = sample_claims if args.sample else claims
        source_name = "sample" if args.sample else "test"
        row = cli.find_claim(source_csv, args.claim)
        if row is None:
            print(f"Claim not found in {source_name} set: {args.claim}")
            sys.exit(1)
        cli.print_claim(row)
        if args.sample:
            print("    (sample claim with expected results)")
        try:
            result = cli.process_single(row)
            cli.print_result(result)
            if args.sample:
                expected = {k: row.get(k, "") for k in SAMPLE_FIELDS}
                cli.print_comparison(result, expected)
        except Exception as e:
            print(f"ERROR: {e}")
            sys.exit(1)
    else:
        cli.run_interactive()


if __name__ == "__main__":
    main()
