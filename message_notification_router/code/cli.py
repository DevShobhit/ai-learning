"""
code/cli.py - Argument parser and runtime configuration for the Message Notification Router.

Parses sys.argv and returns a validated CLIConfig dataclass that main.py uses
to drive the pipeline. Keeping all argparse logic here keeps main.py clean.

Usage (via main.py):
    uv run python code/main.py [OPTIONS]

Run with -h / --help to see the full flag list.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Runtime config ────────────────────────────────────────────────────────────

@dataclass
class CLIConfig:
    # Dataset
    use_sample: bool = False          # --sample: run on sample_messages.csv
    dataset_dir: str = "dataset"      # --dataset-dir: override dataset directory

    # Record targeting
    message_id: Optional[str] = None  # --message-id: single record by ID
    range_start: Optional[int] = None # --range START END
    range_end: Optional[int] = None   #   (inclusive on both ends)

    # LLM control
    no_llm: bool = False              # --no-llm: skip all LLM calls
    mock_llm: str = ""                # --mock-llm [MODE]: use mock provider (no API calls)
    no_eval: bool = False             # --no-eval: skip post-pipeline evaluation
    eval_only: bool = False           # --eval-only: score existing output.csv only

    # Output
    output: Optional[str] = None      # --output: custom output path

    # Logging
    log_level: str = "INFO"           # --log-level
    debug: bool = False               # --debug: shorthand for DEBUG + node trace

    @property
    def effective_log_level(self) -> str:
        return "DEBUG" if self.debug else self.log_level.upper()

    @property
    def messages_file(self) -> str:
        """Resolve which messages CSV to load based on --sample / --test flags."""
        filename = "sample_messages.csv" if self.use_sample else "messages.csv"
        return str(Path(self.dataset_dir) / filename)

    @property
    def output_path(self) -> str:
        if self.output:
            return self.output
        return str(Path(self.dataset_dir) / "output.csv")


# ── Parser definition ─────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python code/main.py",
        description=(
            "Message Notification Router - classify WhatsApp messages as notify / digest / mute.\n\n"
            "Examples:\n"
            "  Run on sample dataset:         python code/main.py --sample\n"
            "  Single message (debug):        python code/main.py --message-id MSG_001 --debug\n"
            "  First 10 messages of test set: python code/main.py --range 0 9\n"
            "  Full run, no LLM:              python code/main.py --no-llm\n"
            "  Score existing output:         python code/main.py --eval-only\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Dataset selection ─────────────────────────────────────────────────────
    ds_group = parser.add_argument_group("dataset selection")

    ds_exclusive = ds_group.add_mutually_exclusive_group()
    ds_exclusive.add_argument(
        "--sample",
        action="store_true",
        default=False,
        help="Run on dataset/sample_messages.csv (30 labeled golden messages)",
    )
    ds_exclusive.add_argument(
        "--test",
        action="store_true",
        default=False,
        help="Run on dataset/messages.csv - full test dataset (default behavior)",
    )

    ds_group.add_argument(
        "--dataset-dir",
        metavar="PATH",
        default=None,
        help="Override the dataset directory (default: value of DATASET_DIR env var or 'dataset')",
    )

    # ── Record targeting ──────────────────────────────────────────────────────
    target_group = parser.add_argument_group("record targeting")

    target_exclusive = target_group.add_mutually_exclusive_group()
    target_exclusive.add_argument(
        "--message-id",
        metavar="MSG_ID",
        default=None,
        help="Process a single message by its message_id and exit",
    )
    target_exclusive.add_argument(
        "--range",
        nargs=2,
        metavar=("START", "END"),
        type=int,
        default=None,
        help=(
            "Process a slice of messages by 0-based index (inclusive). "
            "E.g. --range 0 9 processes the first 10 messages."
        ),
    )

    # ── LLM control ───────────────────────────────────────────────────────────
    llm_group = parser.add_argument_group("LLM control")

    llm_group.add_argument(
        "--no-llm",
        action="store_true",
        default=False,
        help=(
            "Disable all LLM calls. Forces deterministic routing for every message. "
            "Significantly faster; useful for testing data loading and feature extraction."
        ),
    )

    llm_group.add_argument(
        "--mock-llm",
        nargs="?",
        const="rule_based",
        default=None,
        metavar="MODE",
        help=(
            "Route all LLM calls through the zero-API mock provider in code/llm/mock_llm.py. "
            "No keys required. Optional MODE: rule_based (default), deterministic, random, "
            "always_error, alternating. "
            "Also activated by setting MOCK_LLM=<mode> in the environment."
        ),
    )

    eval_exclusive = llm_group.add_mutually_exclusive_group()
    eval_exclusive.add_argument(
        "--no-eval",
        action="store_true",
        default=False,
        help="Skip the evaluation step that runs after the pipeline completes",
    )
    eval_exclusive.add_argument(
        "--eval-only",
        action="store_true",
        default=False,
        help=(
            "Score an existing dataset/output.csv without re-running the pipeline. "
            "Requires output.csv to already exist."
        ),
    )

    # ── Output ────────────────────────────────────────────────────────────────
    out_group = parser.add_argument_group("output")

    out_group.add_argument(
        "--output",
        metavar="PATH",
        default=None,
        help="Write the output CSV to a custom path (default: dataset/output.csv)",
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    log_group = parser.add_argument_group("logging and debug")

    log_exclusive = log_group.add_mutually_exclusive_group()
    log_exclusive.add_argument(
        "--log-level",
        metavar="LEVEL",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL",
                 "debug", "info", "warning", "error", "critical"],
        help="Set log verbosity: DEBUG / INFO / WARNING / ERROR / CRITICAL (default: INFO)",
    )
    log_exclusive.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Shorthand for --log-level DEBUG. Also prints the node trace for every message.",
    )

    return parser


# ── Validation ────────────────────────────────────────────────────────────────

def _validate(config: CLIConfig, parser: argparse.ArgumentParser) -> None:
    """Post-parse cross-flag validation with clear error messages."""

    # --range bounds
    if config.range_start is not None and config.range_end is not None:
        if config.range_start < 0:
            parser.error("--range START must be >= 0")
        if config.range_end < config.range_start:
            parser.error("--range END must be >= START")

    # --eval-only: output.csv must exist
    if config.eval_only:
        out = Path(config.output_path)
        if not out.exists():
            parser.error(
                f"--eval-only requires {out} to already exist. "
                "Run the pipeline first without --eval-only."
            )

    # Warn (don't error) if --no-llm + --eval-only are combined
    if config.no_llm and config.eval_only:
        logger.warning(
            "[cli] --no-llm has no effect when used with --eval-only "
            "(the pipeline is not run at all in eval-only mode)."
        )


# ── Public entry point ────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> CLIConfig:
    """
    Parse command-line arguments and return a validated CLIConfig.

    Pass argv=None to read from sys.argv (normal CLI use).
    Pass an explicit list for programmatic / test use.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Resolve dataset_dir: CLI flag > env var in settings > default
    if args.dataset_dir is not None:
        dataset_dir = args.dataset_dir
    else:
        # Defer settings import to avoid circular at module level
        from config.settings import settings
        dataset_dir = settings.dataset_dir

    # Build config
    range_start: Optional[int] = None
    range_end: Optional[int] = None
    if args.range is not None:
        range_start, range_end = args.range[0], args.range[1]

    config = CLIConfig(
        use_sample=args.sample,
        dataset_dir=dataset_dir,
        message_id=args.message_id,
        range_start=range_start,
        range_end=range_end,
        no_llm=args.no_llm,
        mock_llm=args.mock_llm or "",
        no_eval=args.no_eval,
        eval_only=args.eval_only,
        output=args.output,
        log_level=args.log_level,
        debug=args.debug,
    )

    _validate(config, parser)
    return config
