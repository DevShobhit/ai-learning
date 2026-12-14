# Message Notification Router

An AI-powered WhatsApp notification routing system that classifies every incoming message as `notify`, `digest`, or `mute` using a multi-stage LangGraph pipeline backed by NVIDIA and Groq LLMs.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Environment Variables](#environment-variables)
- [Dependencies](#dependencies)
- [Running the Pipeline](#running-the-pipeline)
- [CLI Reference](#cli-reference)
- [Mock LLM](#mock-llm)
- [Expected Files](#expected-files)
- [Output Format](#output-format)
- [Architecture](#architecture)
- [Key Algorithms and Decisions](#key-algorithms-and-decisions)
- [Folder Structure](#folder-structure)
- [Evaluation](#evaluation)
- [Caching](#caching)
- [Troubleshooting](#troubleshooting)

---

## Quick Start

```bash
# 1. Install uv if you don't have it
pip install uv

# 2. Create the virtual environment and install dependencies
uv sync

# 3. Copy the environment template and fill in your keys
copy .env.example .env   # Windows
cp .env.example .env     # macOS / Linux

# 4. Run on the full test dataset
uv run python code/main.py

# 5. (Optional) Evaluate against the 30 golden samples
uv run python code/evaluation/main.py
```

---

## Environment Variables

Create a `.env` file at the repo root. All keys are optional for a dry run but LLM-path messages will fall back to deterministic routing if both providers are absent.

| Variable | Required | Description |
|---|---|---|
| `NVIDIA_API_KEY` | Recommended | Primary LLM provider (GPT-OSS 120B / 20B / Llama Vision) |
| `GROQ_API_KEY` | Recommended | Fallback text LLM (Llama 3.3 70B) and Whisper ASR |
| `LANGSMITH_API_KEY` | Optional | Push evaluation scores to LangSmith |
| `DATASET_DIR` | Optional | Path to dataset folder (default: `dataset`) |
| `CACHE_DIR` | Optional | Path to disk cache folder (default: `_cache`) |

Example `.env`:

```env
NVIDIA_API_KEY=nvapi-...
GROQ_API_KEY=gsk_...
LANGSMITH_API_KEY=ls__...
DATASET_DIR=dataset
CACHE_DIR=_cache
```

---

## Dependencies

Managed by `uv` via `pyproject.toml`. Key packages:

| Package | Role |
|---|---|
| `langgraph >= 1.2` | Stateful pipeline graph execution |
| `langchain >= 1.3` | LLM abstraction layer |
| `langchain-nvidia-ai-endpoints` | NVIDIA NIM API client |
| `langchain-groq` | Groq API client |
| `groq` | Whisper ASR transcription |
| `langsmith` | Evaluation tracing (optional) |
| `pydantic >= 2` | State and data model validation |
| `pydantic-settings` | `.env` config loading |
| `pandas >= 3` | CSV ingestion and data manipulation |

Install everything:

```bash
uv sync
```

Python `>= 3.13` is required (see `.python-version`).

---

## Running the Pipeline

### Full dataset run (default)

```bash
uv run python code/main.py
```

Reads `dataset/messages.csv`, processes all messages, writes `dataset/output.csv`.

### CLI flags

The entry point accepts structured flags for targeting specific subsets of data, toggling the LLM judge, and controlling verbosity. See [CLI Reference](#cli-reference) below.

---

## CLI Reference

```
uv run python code/main.py [OPTIONS]
```

### Dataset selection

| Flag | Description |
|---|---|
| `--sample` | Run on `dataset/sample_messages.csv` (30 golden messages) |
| `--test` | Run on `dataset/messages.csv` (full test dataset, default) |
| `--dataset-dir PATH` | Override the dataset directory |

### Record targeting

| Flag | Description |
|---|---|
| `--message-id MSG_ID` | Process a single message by ID |
| `--range START END` | Process a slice by 0-based index (e.g. `--range 0 9` for the first 10) |

### LLM control

| Flag | Description |
|---|---|
| `--no-llm` | Skip LLM calls entirely; force deterministic routing for all messages |
| `--mock-llm [MODE]` | Route LLM calls through the zero-API mock (no keys needed). MODE: `rule_based` (default), `deterministic`, `random`, `always_error`, `alternating` |
| `--no-eval` | Skip evaluation scoring after pipeline completes |
| `--eval-only` | Score an existing `output.csv` without re-running the pipeline |

### Output control

| Flag | Description |
|---|---|
| `--output PATH` | Write output CSV to a custom path (default: `dataset/output.csv`) |

### Logging and debug

| Flag | Description |
|---|---|
| `--log-level LEVEL` | Set log verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` (default: `INFO`) |
| `--debug` | Shorthand for `--log-level DEBUG`; also enables node trace in output |

### Examples

```bash
# Run on sample dataset and see evaluation scores
uv run python code/main.py --sample

# Inspect one specific message with full debug output
uv run python code/main.py --message-id MSG_001 --debug

# Test the first 10 messages from the full dataset
uv run python code/main.py --range 0 9

# Full run without LLM (fast, deterministic only)
uv run python code/main.py --no-llm

# Full pipeline with mock LLM (rule-based, no API keys needed)
uv run python code/main.py --mock-llm

# Mock LLM with a specific mode (deterministic, always same output)
uv run python code/main.py --sample --mock-llm deterministic --debug

# Score an existing output without re-running
uv run python code/main.py --eval-only

# Run sample dataset, custom output path, WARNING level logs only
uv run python code/main.py --sample --output results/sample_out.csv --log-level WARNING
```

---

## Mock LLM

`code/llm/mock_llm.py` is a zero-API drop-in that replaces the NVIDIA and Groq providers. It implements the same LangChain `Runnable` interface (`ainvoke`, `with_structured_output`) so the full graph runs end-to-end without any API keys or network calls.

### Activation

**CLI flag** (recommended for interactive use):

```bash
uv run python code/main.py --mock-llm                     # rule_based mode
uv run python code/main.py --mock-llm deterministic       # always same output
uv run python code/main.py --mock-llm always_error        # test fallback path
uv run python code/main.py --sample --mock-llm --debug    # full debug run
```

**Environment variable** (useful in CI or scripts):

```bash
MOCK_LLM=rule_based uv run python code/main.py --sample
MOCK_LLM=1          uv run python code/main.py           # 1/true/yes → rule_based
MOCK_LLM_LATENCY=0.05 MOCK_LLM=rule_based uv run python code/main.py  # simulate 50ms latency
```

### Modes

| Mode | Behaviour |
|---|---|
| `rule_based` | Inspects the assembled prompt for keyword signals (urgency, safety level, DND, opt-out, spam, etc.) and returns a contextually plausible decision. Best for realistic end-to-end testing. |
| `deterministic` | Returns the same fixed action/type/confidence on every call. Controlled via `fixed_action`, `fixed_type`, `fixed_confidence` constructor args. Good for verifying output format and CSV structure. |
| `random` | Returns a random valid decision each call. Stress-tests validation and fallback layers. |
| `always_error` | Raises `RuntimeError` on every call. Tests the `LLMFallbackExhaustedError` path and the safe-digest fallback in `invoke_llm_with_retry`. |
| `alternating` | Alternates between raising (odd calls) and succeeding (even calls). Tests per-attempt retry logic in `fallback_middleware`. |

### Programmatic use in tests

```python
from llm.mock_llm import MockLLM, MockMode, get_mock_client, activate_mock_providers
from graph.state import LLMDecision

# Direct usage
client = get_mock_client("rule_based")
result = await client.ainvoke("...prompt...")
# result.content is a JSON string matching the routing_decision_v1 schema

# Structured output (returns LLMDecision directly)
chain = client.with_structured_output(LLMDecision)
decision = await chain.ainvoke("...prompt...")
assert isinstance(decision, LLMDecision)

# Patch providers for a full integration test
mock = activate_mock_providers(mode=MockMode.DETERMINISTIC, fixed_action="notify", record_calls=True)
# ... run pipeline ...
print(mock.call_log)  # inspect all calls made during the run
```

### Rule-based keyword signals

The `rule_based` mode maps prompt content to decisions in this priority order:

1. Safety Level 0 or scam/phishing/injection keywords → `mute / scam / 0.90`
2. Spam / repetition / heavy forwarding → `mute / spam / 0.85`
3. Urgency keywords (urgent, ASAP, emergency) → `notify / urgent / 0.87`
4. Payment keywords (OTP, invoice, transaction) → `notify / payment / 0.83`
5. Personal conversation type → `notify / personal / 0.80`
6. Group muted → `digest / event / 0.78`
7. Opted-out or promotional keywords → `mute / promotion / 0.82`
8. Recent order + business verified → `notify / business_update / 0.80`
9. DND / quiet hours active → `digest / unknown / 0.77`
10. Default → `digest / unknown / 0.75`

---

## Expected Files

The pipeline reads from `dataset/` and expects all of the following files to be present:

```
dataset/
├── messages.csv                 # Primary input — all messages to route
├── sample_messages.csv          # 30 labeled golden samples (used for eval)
├── users.csv                    # User profiles with quiet hours and stats
├── groups.csv                   # Group metadata
├── group_members.csv            # Per-user group membership and mute state
├── business_accounts.csv        # Business verification and domain info
├── user_business_history.csv    # Opt-out and recent order per user+business
├── message_history.csv          # Historical messages for evidence retrieval
├── message_events.csv           # Open / dismiss / reply events per message
├── images.csv                   # Image metadata for media messages
├── voice_notes.csv              # Voice note metadata for audio messages
├── daily_notification_summary.csv  # Aggregated daily stats per user
└── media/
    ├── images/                  # Image files (JPG/PNG) for OCR
    └── audio/                   # Audio files (MP3/WAV) for ASR
```

---

## Output Format

`dataset/output.csv` (one row per message):

```
message_id,action,message_type,reason,confidence,evidence_message_ids
```

| Column | Values |
|---|---|
| `message_id` | Matches input `messages.csv` |
| `action` | `notify` / `digest` / `mute` |
| `message_type` | `personal`, `urgent`, `event`, `payment`, `business_update`, `promotion`, `greeting`, `forward`, `spam`, `scam`, `unknown` |
| `reason` | Short natural-language explanation of the decision |
| `confidence` | Float in `[0.75, 0.92]` |
| `evidence_message_ids` | Semicolon-separated historical message IDs, or `none` |

---

## Architecture

### Pipeline overview

Every message travels through a compiled LangGraph `StateGraph`. The graph shares a single `RouterState` TypedDict that each node reads and updates.

```
                        ┌─────────────────────────────────┐
                        │  normalize_text_and_build_indexes│
                        └──────────────┬──────────────────┘
                                       │
                        ┌──────────────▼──────────────────┐
                        │  run_parallel_safety_detectors   │  (5 detectors, async fan-out)
                        └──────────────┬──────────────────┘
                                       │
                        ┌──────────────▼──────────────────┐
                        │       combine_safety_scores      │
                        └──────────────┬──────────────────┘
                                       │
               ┌───────────────────────┴──────────────────────┐
            VETO (risk ≥ 0.90)                            SAFE (risk < 0.90)
               │                                               │
  ┌────────────▼───────────┐                 ┌────────────────▼────────────────┐
  │  apply_safety_block    │                 │       extract_features          │
  └────────────┬───────────┘                 └────────────────┬────────────────┘
               │                                              │
               │                            ┌────────────────▼────────────────┐
               │                            │      detect_repetition_spam     │
               │                            └────────────────┬────────────────┘
               │                                             │
               │                            ┌───────────────▼─────────────────┐
               │                            │      classify_message_type      │
               │                            └───────────────┬─────────────────┘
               │                                            │
               │                            ┌──────────────▼──────────────────┐
               │                            │       evaluate_hard_gates       │
               │                            └──────────────┬──────────────────┘
               │                                           │
               │                            ┌─────────────▼───────────────────┐
               │                            │      select_processing_path     │
               │                            └──┬──────────┬──────────┬────────┘
               │                               │          │          │
               │                    DETERMINISTIC        MEDIA    LLM_RESERVE
               │                        │          ┌─────┴─────┐      │
               │                        │     extract_media  assemble_llm_context
               │                        │     scan_media          │
               │                        │          └─────┬─────┘       │
               │                        │         invoke_llm_with_retry│
               │                        │         parse_and_validate   │
               │                        │                              │
               │                        └──────────────┬──────────────┘
               │                                       │
               │                        ┌──────────────▼──────────────────┐
               │                        │      select_evidence_cascade    │
               │                        └──────────────┬──────────────────┘
               │                                       │
               │                        ┌──────────────▼──────────────────┐
               │                        │       calibrate_confidence      │
               │                        └──────────────┬──────────────────┘
               │                                       │
               └───────────────────────────────────────┤
                                                        │
                                        ┌───────────────▼─────────────────┐
                                        │     generate_reason_template    │
                                        └───────────────┬─────────────────┘
                                                        │
                                        ┌───────────────▼─────────────────┐
                                        │        validate_output_row      │
                                        └───────────────┬─────────────────┘
                                                        │
                                        ┌───────────────▼─────────────────┐
                                        │         write_output_csv        │
                                        └─────────────────────────────────┘
```

### Processing paths

After hard-gate evaluation, each message is assigned one of three paths:

| Path | Condition | What happens |
|---|---|---|
| `veto` | Safety risk score ≥ 0.90 | Skips all feature work; hard `mute` as `scam` |
| `deterministic` | Has template match ≥ 0.72 and no media | Action decided from type nudge table + gate + personalization shift |
| `media` | `media_type` is `image` or `voice` | OCR (NVIDIA Vision) or ASR (Groq Whisper) → then LLM routing |
| `llm_reserve` | No strong template match or ambiguous | Full LLM call with assembled context |

---

## Key Algorithms and Decisions

### 1. Safety scoring — probabilistic OR

Five detectors run concurrently (injection, phishing, impersonation, pressure, forward-abuse). Their individual risk strengths are combined using a **probabilistic-OR** formula:

```
combined_risk = 1 - ∏(1 - strength_i)
```

This avoids false negatives from a single weak signal while preventing any single strong detector from being overshadowed. Risk ≥ 0.90 triggers a hard veto (mute + scam), risk ≥ 0.70 flags level-1 (elevated scrutiny).

### 2. Message type classification — deterministic hierarchy

Type is decided in priority order: scam → spam → urgent → payment → business → group → personal. This prevents a genuinely urgent payment message from being misclassified as a promotion just because it comes from a business account.

### 3. Hard gates — override before LLM

Four gates fire before any LLM call:

- **G2** — group muted: non-urgent group messages go to `digest` or `mute`
- **G3** — business opt-out: promotional messages from opted-out businesses always `mute`
- **G4** — DND quiet hours: non-urgent messages during user's quiet window go to `digest`
- **G5** — trusted rescue: verified business with a recent order and urgent/payment type always `notify`

Gates have weight 8.0 and always override LLM output, which makes the most important user preferences deterministic and auditable.

### 4. Personalization threshold shift

Users with a 30-day open rate > 0.70 (high engagers) get a -0.15 threshold shift — `digest` candidates are upgraded to `notify`. Users below 0.40 open rate (avoiders) get +0.20 — `notify` candidates are downgraded to `digest`. This is skipped for safety-critical types (urgent, scam, spam, payment).

### 5. Evidence cascade — five retrieval tiers

Evidence is fetched in priority order and stops once `max_count` (3) is reached:

1. Fuzzy text match ≥ 0.85 in conversation history (exact tier)
2. Same `media_id` in any prior message
3. Fuzzy text match ≥ 0.72 in conversation history
4. Same sender within the conversation
5. Same business account

Evidence feeds both confidence calibration (+0.07–0.10 boost per tier) and the LLM context assembly, grounding the LLM decision in verifiable past behavior.

### 6. LLM fallback chain

NVIDIA NIM (`gpt-oss-120b`) is tried first with exponential backoff (up to 3 attempts). If all NVIDIA attempts fail, Groq (`llama-3.3-70b-versatile`) is tried. If both fail, a deterministic fallback applies the type-nudge table directly. This means the pipeline never stalls on an API outage.

### 7. Confidence calibration

Final confidence is clamped to `[0.75, 0.92]`. The upper cap exists because a single message rarely warrants near-certainty — routing errors at very high confidence are harder for users to override. The lower floor ensures no prediction is presented as a coin-flip.

### 8. LLM cache

All LLM responses are cached on disk keyed by `sha256(model_name + prompt)`. Re-running the pipeline on the same dataset costs zero LLM credits as long as the messages and context haven't changed.

---

## Folder Structure

```
code/
├── main.py                          # Entry point — orchestrates loading, graph, and output
├── exceptions.py                    # Typed exception hierarchy
│
├── config/
│   ├── settings.py                  # Pydantic-settings: env vars and defaults
│   ├── pipeline.yaml                # Tunable thresholds (confidence, gates, evidence)
│   └── models.yaml                  # Model names and retry config
│
├── dataio/
│   ├── loaders.py                   # Load all 12 CSVs into a DataBundle
│   ├── normalizer.py                # NFKC text normalisation, DND window parsing
│   ├── indexer.py                   # Build lookup indexes (conversation, template, sender, media, business)
│   └── models.py                    # DataBundle Pydantic model
│
├── graph/
│   ├── builder.py                   # Compile the LangGraph StateGraph with all 20 nodes
│   ├── state.py                     # RouterState TypedDict + all input/output Pydantic models
│   └── nodes/                       # One file per graph node (20 nodes total)
│       ├── normalize_text_and_build_indexes.py
│       ├── run_parallel_safety_detectors.py
│       ├── combine_safety_scores.py
│       ├── apply_safety_block.py    # Veto fast path
│       ├── extract_features.py
│       ├── detect_repetition_spam.py
│       ├── classify_message_type.py
│       ├── evaluate_hard_gates.py
│       ├── select_processing_path.py
│       ├── decide_action_deterministic.py
│       ├── extract_media_content.py # OCR (NVIDIA Vision) + ASR (Groq Whisper)
│       ├── scan_media_for_injections.py
│       ├── assemble_llm_context.py
│       ├── invoke_llm_with_retry.py
│       ├── parse_and_validate_llm_output.py
│       ├── select_evidence_cascade.py
│       ├── calibrate_confidence.py
│       ├── generate_reason_template.py
│       ├── validate_output_row.py
│       └── write_output_csv.py      # Accumulates rows; flushed once after all messages
│
├── safety/
│   ├── aggregator.py                # Async fan-out to all detectors + probabilistic-OR combiner
│   ├── veto_policy.py               # Hard mute decision for safety_level == 0
│   └── detectors/
│       ├── base.py                  # BaseDetector ABC
│       ├── injection_detector.py    # Prompt injection patterns
│       ├── phishing_detector.py     # URL and credential-harvesting patterns
│       ├── impersonation_detector.py
│       ├── pressure_detector.py     # Urgency / scarcity manipulation
│       └── forward_abuse_detector.py
│
├── features/
│   ├── extractors/
│   │   ├── behavioral_extractor.py  # Open/dismiss/reply rates, group membership, business flags
│   │   ├── historical_extractor.py  # Template match score and reaction mode from history
│   │   └── contextual_extractor.py  # Keyword detection (urgency, payment), DND window
│   └── matchers/
│       ├── template_matcher.py      # difflib SequenceMatcher fuzzy matching
│       └── hybrid_retriever.py      # Combined exact + fuzzy retrieval
│
├── decision/
│   ├── type_classifier.py           # Deterministic hierarchy for message type
│   ├── gate_evaluator.py            # Hard gates G2–G5
│   ├── action_decider.py            # Type-nudge table + personalization shift
│   └── repetition_detector.py      # Repetition / spam detection
│
├── evidence/
│   ├── evidence_selector.py         # Five-tier evidence cascade
│   ├── confidence_calibrator.py     # Evidence and signal-agreement boosts
│   └── reason_generator.py          # Template-based reason string generation
│
├── llm/
│   ├── providers.py                 # NVIDIA and Groq client factory
│   ├── fallback_middleware.py       # Primary → fallback retry chain
│   ├── context_builder.py           # Assemble structured LLM prompt context
│   ├── response_parser.py           # Parse and validate JSON LLM output
│   ├── pii_middleware.py            # Strip PII before sending to LLM
│   ├── llm_cache.py                 # sha256-keyed disk cache for LLM responses
│   ├── mock_llm.py                  # Zero-API mock: rule_based / deterministic / random / error modes
│   └── prompts/
│       ├── routing_decision_v1.yaml # Main routing prompt template
│       ├── ocr_extraction_v1.yaml   # Image OCR prompt
│       └── asr_extraction_v1.yaml   # Audio transcription prompt
│
├── media/
│   ├── asr_extractor.py             # Groq Whisper transcription + injection scan
│   ├── ocr_extractor.py             # NVIDIA Vision OCR + injection scan
│   ├── injection_scanner.py         # Post-extraction injection pattern check
│   ├── integrity_checker.py         # File existence and format validation
│   └── media_cache.py               # sha256-keyed disk cache for media extractions
│
├── validation/                      # Output row invariant checks
│   └── ...
│
└── evaluation/
    ├── main.py                      # Evaluation entry point
    ├── holistic_scorer.py           # Weighted holistic scoring formula
    ├── eval_cache.py                # sha256-keyed cache for eval results
    └── langsmith_reporter.py        # Push scores to LangSmith
```

---

## Evaluation

Run scoring against the 30 golden samples in `sample_messages.csv`:

```bash
uv run python code/evaluation/main.py
```

The holistic score formula:

```
score = 0.40 × action_match
      + 0.25 × type_match
      + 0.20 × reason_quality
      + 0.15 × confidence_accuracy
```

- `action_match` — exact match only (categorical)
- `type_match` — 1.0 exact, 0.5 if adjacent in the type hierarchy, 0.0 otherwise
- `reason_quality` — heuristic: keyword overlap, length (20–150 chars), action-consistent language
- `confidence_accuracy` — penalised linearly for deviation from gold: `max(0, 1 - |pred - gold| × 5)`

Results are cached by `sha256(output.csv)` so repeated scoring costs nothing. If `LANGSMITH_API_KEY` is set, per-message scores are pushed to the configured LangSmith project.

---

## Caching

Three independent disk caches live under `_cache/` (configurable via `CACHE_DIR`):

| Cache | Location | Key |
|---|---|---|
| LLM responses | `_cache/llm/` | `sha256(model + prompt)` |
| Media extractions (OCR/ASR) | `_cache/media/` | `sha256(file content)` |
| Evaluation results | `_cache/eval/` | `sha256(output.csv content)` |

All caches are indefinite (no TTL). Delete `_cache/` to force a full re-run from scratch.

---

## Troubleshooting

**`DataLoadError: Required CSV file missing`**
Check that all 12 files listed in [Expected Files](#expected-files) exist inside `dataset/`.

**`LLMFallbackExhaustedError`**
Both NVIDIA and Groq failed. Check that `NVIDIA_API_KEY` and `GROQ_API_KEY` are set correctly in `.env`. The pipeline will still produce output using deterministic fallback routing.

**Messages always routed via `llm_reserve`**
The template index is empty or `message_history.csv` has no rows. Deterministic path requires a template match ≥ 0.72.

**`output.csv` has fewer rows than `messages.csv`**
The pipeline caught an exception mid-run for some messages. Check logs for `[main] Unhandled exception` lines. A safe fallback row (`digest`, confidence 0.75) is written for each failed message so the row count should still match.

**Evaluation shows 0 scored rows**
Run the pipeline first (`python code/main.py`) so `dataset/output.csv` exists before calling `evaluation/main.py`.

**Where decisions happen**
The routing decision is finalized in one of three places depending on the processing path:
- `graph/nodes/apply_safety_block.py` — veto path
- `graph/nodes/decide_action_deterministic.py` — deterministic path
- `graph/nodes/parse_and_validate_llm_output.py` — LLM paths

If something is misrouted, start at `graph/nodes/select_processing_path.py` to see which path was chosen, then follow to the appropriate decision node.
