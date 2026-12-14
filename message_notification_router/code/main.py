"""
code/main.py - Entry point for the Message Notification Router.

Usage:
    uv run python code/main.py [OPTIONS]
    uv run python code/main.py --help

Common examples:
    python code/main.py                         # full test dataset
    python code/main.py --sample                # 30-message golden set
    python code/main.py --message-id MSG_001    # single record
    python code/main.py --range 0 9             # first 10 messages
    python code/main.py --no-llm                # deterministic only
    python code/main.py --eval-only             # score existing output.csv
    python code/main.py --debug                 # DEBUG logs + node trace
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections import Counter
from pathlib import Path

# Ensure the code/ directory is on the Python path when running as
# `python code/main.py` from the repo root.
sys.path.insert(0, str(Path(__file__).parent))

# ── CLI must be parsed before settings are touched so --dataset-dir can ──────
# ── override DATASET_DIR before Settings() reads it.                    ──────
from cli import CLIConfig, parse_args
from progress import ProgressBar


def _configure_logging(config: CLIConfig) -> None:
    """Set up root logger based on CLI flags. Call once before any other import."""
    level = getattr(logging, config.effective_log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,  # override any default handlers already attached
    )
    # Quieten noisy third-party loggers unless we're in DEBUG
    if level > logging.DEBUG:
        for noisy in ("httpx", "httpcore", "openai", "groq", "langchain", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ── Mock LLM activation ───────────────────────────────────────────────────────

def _maybe_activate_mock(config: CLIConfig) -> None:
    """
    Activate the mock LLM provider if --mock-llm was passed or MOCK_LLM env var
    is set. The env var is the primary signal; --mock-llm overrides it.
    """
    import os
    from llm.mock_llm import activate_mock_providers, MockMode

    # CLI flag takes priority over env var
    if config.mock_llm:
        os.environ["MOCK_LLM"] = config.mock_llm  # so maybe_activate_from_env sees it

    from llm.mock_llm import maybe_activate_from_env
    instance = maybe_activate_from_env()
    if instance:
        logger.info(
            "[main] Mock LLM active - mode=%s. No API calls will be made.",
            instance.mode.value,
        )


# ── State factory ─────────────────────────────────────────────────────────────

def _build_initial_state(message, indexes, datasets_dict: dict) -> dict:
    """Return a fully-initialised RouterState dict for one message."""
    return {
        "message": message,
        "indexes": indexes,
        "datasets": datasets_dict,
        # Safety
        "detection_results": [],
        "safety_result": None,
        # Features
        "features": None,
        "repetition_spam": None,
        # Classification & decision
        "message_type": None,
        "type_confidence": None,
        "gate_result": None,
        "route_path": None,
        # Media
        "media_extracted": None,
        "manipulation_flags": [],
        "media_injection_detected": False,
        # LLM
        "llm_context": None,
        "llm_raw_response": None,
        "llm_decision": None,
        "llm_cache_hit": False,
        # Decision assembly
        "action": None,
        "evidence": [],
        "confidence": None,
        "reason": None,
        # Validation
        "validation_passed": False,
        "fallback_used": False,
        "fallback_reason": None,
        # Metadata
        "processing_path": None,
        "node_trace": [],
    }


# ── Single-message runner ─────────────────────────────────────────────────────

async def _run_one(
    graph,
    message,
    indexes,
    datasets_dict: dict,
    config: CLIConfig,
) -> dict:
    """
    Run the graph for a single message. Catches all exceptions so the pipeline
    never stops early. Returns the final state dict (may be partial on error).
    """
    state = _build_initial_state(message, indexes, datasets_dict)
    try:
        result = await graph.ainvoke(state)
        if config.debug and result.get("node_trace"):
            logger.debug(
                "[trace] msg=%s path=%s nodes=%s",
                message.message_id,
                result.get("processing_path") or result.get("route_path"),
                " -> ".join(result["node_trace"]),
            )
        return result
    except Exception as exc:
        logger.error(
            "[main] Unhandled exception for msg=%s: %s",
            message.message_id,
            exc,
            exc_info=True,
        )
        # Produce a safe fallback row so we still get the correct number of output rows.
        from graph.nodes.write_output_csv import write_output_csv

        fallback_state = {
            **state,
            "action": "digest",
            "message_type": "unknown",
            "reason": "Pipeline error; fallback routing applied.",
            "confidence": 0.75,
            "evidence": [],
            "fallback_used": True,
            "node_trace": state.get("node_trace", []) + ["error_fallback"],
        }
        await write_output_csv(fallback_state)
        return fallback_state


# ── No-LLM graph wrapper ──────────────────────────────────────────────────────

def _patch_graph_for_no_llm(graph):
    """
    Monkeypatch the compiled LangGraph to replace the LLM invocation node with
    a stub that falls back to the deterministic decider. This avoids rebuilding
    the graph and keeps all other nodes intact.
    """
    import graph.nodes.invoke_llm_with_retry as llm_node_module
    from graph.state import LLMDecision

    async def _stub_llm(state: dict) -> dict:
        logger.debug("[no-llm] LLM call skipped; applying deterministic fallback.")
        # Produce a neutral LLMDecision so parse_and_validate_llm_output has
        # something to work with. The action will be overridden by
        # decide_action_deterministic if the path switches, but for llm_reserve
        # messages we produce a digest default here.
        decision = LLMDecision(
            action="digest",
            message_type=state.get("message_type") or "unknown",
            reason="LLM disabled; deterministic routing applied.",
            confidence=0.75,
            evidence_message_ids=[],
        )
        trace = state.get("node_trace", []) + ["invoke_llm_with_retry_stub"]
        return {
            "llm_decision": decision,
            "llm_raw_response": '{"action":"digest","message_type":"unknown","reason":"no-llm","confidence":0.75,"evidence_message_ids":[]}',
            "llm_cache_hit": False,
            "node_trace": trace,
        }

    # Replace the function that the compiled graph will call
    llm_node_module.invoke_llm_with_retry = _stub_llm
    logger.info("[main] LLM calls disabled via --no-llm; deterministic fallback active.")
    return graph


# ── Message filtering helpers ─────────────────────────────────────────────────

def _apply_message_filter(
    messages: list,
    config: CLIConfig,
) -> list:
    """
    Return the subset of messages selected by CLI flags.

    Priority order:
        1. --message-id  -> single record (exits with error if not found)
        2. --range       -> index slice
        3. (default)     -> all messages
    """
    if config.message_id is not None:
        matched = [m for m in messages if m.message_id == config.message_id]
        if not matched:
            logger.error(
                "[main] --message-id '%s' not found in %s",
                config.message_id,
                config.messages_file,
            )
            sys.exit(1)
        logger.info("[main] Single-message mode: %s", config.message_id)
        return matched

    if config.range_start is not None and config.range_end is not None:
        sliced = messages[config.range_start : config.range_end + 1]
        if not sliced:
            logger.error(
                "[main] --range %d %d produced no messages (total available: %d)",
                config.range_start,
                config.range_end,
                len(messages),
            )
            sys.exit(1)
        logger.info(
            "[main] Range mode: messages[%d:%d] -> %d messages",
            config.range_start,
            config.range_end + 1,
            len(sliced),
        )
        return sliced

    return messages


# ── Evaluation runner ─────────────────────────────────────────────────────────

def _run_evaluation(config: CLIConfig) -> None:
    """Run the holistic evaluator against dataset/sample_messages.csv."""
    logger.info("[main] Running evaluation...")
    try:
        # Temporarily point the evaluator at the correct dataset dir and output
        from config.settings import settings
        import evaluation.main as eval_main

        # Patch settings so the evaluator uses the same dataset_dir
        original_dir = settings.dataset_dir
        settings.dataset_dir = config.dataset_dir  # type: ignore[assignment]
        try:
            eval_main.main()
        finally:
            settings.dataset_dir = original_dir  # type: ignore[assignment]
    except SystemExit:
        pass  # eval/main.py calls sys.exit(1) on missing files; don't propagate
    except Exception as exc:
        logger.warning("[main] Evaluation step failed: %s", exc, exc_info=config.debug)


# ── Core async pipeline ───────────────────────────────────────────────────────

async def run_pipeline(config: CLIConfig) -> int:
    """
    Load data, build and run the graph, write output.

    Returns the number of rows written to the output CSV.
    """
    from config.settings import settings
    from dataio.loaders import load_all_datasets
    from dataio.normalizer import normalize_all_messages
    from dataio.indexer import build_indexes
    from graph.builder import build_router_graph
    from graph.nodes.write_output_csv import flush_output_csv, reset_output

    t0 = time.monotonic()

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading datasets from '%s'...", config.dataset_dir)
    bundle = load_all_datasets(config.dataset_dir)

    # ── Normalise and index ───────────────────────────────────────────────────
    logger.info("Normalising messages and building lookup indexes...")
    all_messages = normalize_all_messages(bundle)
    indexes = build_indexes(bundle, all_messages)
    datasets_dict = bundle.model_dump()

    # ── Select target messages ────────────────────────────────────────────────
    # When --sample is set, load from sample_messages.csv; the loaders always
    # load both files into DataBundle, so we just re-normalise from sample.
    if config.use_sample:
        logger.info("Sample mode: normalising sample_messages.csv...")
        from dataio.normalizer import normalize_message
        sample_records = bundle.sample_messages.to_dict(orient="records")
        candidate_messages = [normalize_message(r) for r in sample_records]
        logger.info("Sample dataset: %d messages", len(candidate_messages))
    else:
        candidate_messages = all_messages

    messages = _apply_message_filter(candidate_messages, config)
    logger.info("Target: %d message(s) to process.", len(messages))

    # ── Build graph ───────────────────────────────────────────────────────────
    logger.info("Compiling router graph...")
    graph = build_router_graph()

    if config.no_llm:
        graph = _patch_graph_for_no_llm(graph)

    reset_output()

    # ── Progress bar ──────────────────────────────────────────────────────────
    bar = ProgressBar(total=len(messages), label="Routing messages")
    bar.start()

    path_counts: Counter = Counter()
    fallback_count = 0

    for i, msg in enumerate(messages, start=1):
        result = await _run_one(graph, msg, indexes, datasets_dict, config)

        path = result.get("processing_path") or result.get("route_path") or "unknown"
        is_fallback = bool(result.get("fallback_used"))
        path_counts[path] += 1
        if is_fallback:
            fallback_count += 1

        action = result.get("action", "?")
        bar.update(
            path=path,
            fallback=is_fallback,
            label_suffix=f"last={msg.message_id} -> {action}",
        )

        # Periodic structured log (non-TTY friendly; bar handles TTY case)
        if i % 10 == 0 or i == len(messages):
            logger.info(
                "  [%d/%d] processed | paths so far: %s",
                i,
                len(messages),
                dict(path_counts),
            )

    bar.close()

    # ── Flush CSV ─────────────────────────────────────────────────────────────
    output_path = config.output_path
    rows_written = flush_output_csv(output_path)

    elapsed = time.monotonic() - t0
    logger.info(
        "Done in %.1fs - wrote %d rows to %s",
        elapsed,
        rows_written,
        output_path,
    )
    logger.info(
        "Path distribution: %s",
        dict(sorted(path_counts.items(), key=lambda x: -x[1])),
    )
    if fallback_count:
        logger.warning("Fallback rows: %d / %d", fallback_count, len(messages))

    return rows_written


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    config = parse_args()
    _configure_logging(config)

    logger.debug("[main] Effective config: %s", config)

    # Activate mock LLM before any graph imports touch providers
    _maybe_activate_mock(config)

    if config.eval_only:
        logger.info("[main] --eval-only: scoring existing output.csv, skipping pipeline.")
        _run_evaluation(config)
        return

    rows = asyncio.run(run_pipeline(config))

    if rows == 0:
        logger.error("[main] Pipeline produced 0 rows. Check logs for errors.")
        sys.exit(1)

    if not config.no_eval:
        _run_evaluation(config)


if __name__ == "__main__":
    main()
