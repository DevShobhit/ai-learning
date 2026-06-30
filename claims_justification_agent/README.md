# Claim Verification System

Multi-modal evidence review system for damage claims. Verifies visual evidence across **cars**, **laptops**, and **packages** using VLM + LLM pipelines built with LangGraph.

---

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Folder Structure](#folder-structure)
- [Pipeline Stages](#pipeline-stages)
- [Configuration](#configuration)
- [Usage](#usage)
- [Models](#models)
- [Dependencies](#dependencies)

---

## Quick Start

```bash
# 1. Clone and enter the code directory
cd code/

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt   

# or use uv
uv sync # Refer https://docs.astral.sh/uv/ 

# 4. Set up environment
cp .env.example .env
# Edit .env and add your NVIDIA_API_KEY

# 5. Run on sample claims (evaluation)
python evaluation/main.py

# 6. Run on full dataset (production)
python main.py
```

---

## Architecture

The system uses a **7-node LangGraph pipeline** with conditional error gates after every stage. If any node encounters a blocking error, the pipeline diverts to an error handler that produces a safe-fallback output.

### Pipeline Flow

```
                    ┌─────────────────────┐
                    │   parse_claim       │  Extract sub-claims from conversation
                    │   (LLM: text)       │  via structured output
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   analyze_images    │  Per-image VLM analysis
                    │   (LLM: vision)     │  1 image per call, rate-limited
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   batch_images      │  Deterministic aggregation
                    │   (rule-based)      │  of per-image results
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   check_evidence    │  Evidence requirements gate
                    │   (rule-based)      │  against minimum standards
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   merger            │  LLM fusion of all signals
                    │   (LLM: text)       │  → final verdict
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   risk              │  LLM risk flags + severity
                    │   (LLM: text)       │  assessment
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   format_output     │  Deterministic CSV row
                    │   (rule-based)      │  assembly
                    └─────────────────────┘

        Any node ──blocking error──► error_handler ──► END
```

### Node Details

| # | Node | Type | Model | Purpose |
|---|---|---|---|---|
| 1 | `parse_claim` | LLM | Llama 3.3 70B | Extract structured sub-claims from conversation |
| 2 | `analyze_images` | LLM | Llama 3.2 11B Vision | Analyze each image for object, damage, quality |
| 3 | `batch_images` | Rule | — | Aggregate per-image results into batch summary |
| 4 | `check_evidence` | Rule | — | Verify evidence meets minimum requirements |
| 5 | `merger` | LLM | Llama 3.3 70B | Fuse all signals into final verdict |
| 6 | `risk` | LLM | Llama 3.3 70B | Risk flags and severity assessment |
| 7 | `format_output` | Rule | — | Assemble output CSV row |

---

## Folder Structure

```
code/
├── main.py                 # Production entry point — processes claims.csv → output.csv
├── cli.py                  # Interactive CLI for debugging and exploration
├── config.py               # All configuration: paths, models, env vars
├── graph.py                # LangGraph pipeline definition and execution
├── models.py               # Pydantic models: ClaimState, VLMOutput, OutputRow, etc.
├── prompts.py              # System/user prompts for all LLM nodes
├── llm.py                  # LLMFactory — singleton ChatNVIDIA instances
├── cache.py                # ImageAnalysisCache — persistent file-based cache
├── .env.example            # Environment variable template
│
├── nodes/                  # Pipeline node implementations
│   ├── __init__.py         # Exports all node functions
│   ├── claim_parser.py     # parse_claim_node
│   ├── image_analyzer.py   # analyze_images_node
│   ├── image_results_merger.py  # batch_images_node (deterministic)
│   ├── evidence_checker.py # check_evidence_node (deterministic)
│   ├── merger_node.py      # merger_node (LLM fusion)
│   ├── risk_accessor.py    # risk_node (LLM risk assessment)
│   ├── output_formatter.py # format_output_node (deterministic)
│   └── error_handler_node.py  # error_handler_node (safe fallback)
│
├── utils/                  # Shared utilities
│   ├── __init__.py         # Re-exports public API
│   ├── io.py               # CSV I/O, image encoding, path resolution
│   ├── evidence.py         # Evidence evaluation helpers, cross-image checks
│   └── vlm.py              # VLM response parsing, JSON extraction, fallbacks
│
└── evaluation/             # Evaluation system
    ├── main.py             # Entry point — runs on sample_claims.csv
    ├── evaluator.py        # OperationalAnalyzer — cost, latency, health
    └── README.md           # Evaluation documentation
```

---

## Pipeline Stages

### 1. Claim Parsing (`nodes/claim_parser.py`)
- Receives: conversation text + claim object type
- Uses structured output bound to `ParsedClaim` schema
- Extracts sub-claims (issue_type + object_part pairs)
- Detects manipulation attempts
- Detects languages used

### 2. Image Analysis (`nodes/image_analyzer.py`)
- Processes each image independently (1 VLM call per image)
- Uses 3-tier fallback: structured output → PydanticOutputParser → keyword extraction
- Returns `ImageAnalysis` with object detection, damage assessment, quality flags
- Includes cross-image matching features (key_identification_feature)
- Rate-limited via `VLM_DELAY` config

### 3. Batch Aggregation (`nodes/image_results_merger.py`)
- Deterministic rule-based aggregation
- Counts assessable/damage images
- Merges quality and authenticity flags
- Selects best supporting images by confidence

### 4. Evidence Checking (`nodes/evidence_checker.py`)
- Validates against `evidence_requirements.csv`
- Checks image count, damage visibility, confidence levels
- Cross-image consistency check (detects mismatched objects)
- Returns pass/fail with specific reason

### 5. Merger (`nodes/merger_node.py`)
- LLM-based signal fusion
- Receives: parsed claim, image analyses, batch summary, evidence status, user history
- Produces: final verdict (supported/contradicted/NEI), justifications
- Cross-image comparison for multi-image claims

### 6. Risk Assessment (`nodes/risk_accessor.py`)
- LLM-based risk scoring
- Additive risk flags from quality, authenticity, cross-image checks
- Severity: none/low/medium/high/unknown
- Manual review triggers for high-risk combinations

### 7. Output Formatting (`nodes/output_formatter.py`)
- Deterministic transformation to flat CSV schema
- Safe fallbacks for None values
- Semicolon-joined lists for multi-value fields

---

## Configuration

All settings in `config.py`, overridable via environment variables or `.env` file:

| Variable | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | — | Required. NVIDIA API key |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | API endpoint |
| `TEXT_MODEL` | `meta/llama-3.3-70b-instruct` | Text LLM model |
| `VISION_MODEL` | `meta/llama-3.2-11b-vision-instruct` | Vision LLM model |
| `VLM_DELAY` | `1.0` | Seconds between VLM calls (rate limiting) |
| `CACHE_ENABLED` | `false` | Enable image analysis caching |
| `CACHE_DIR` | `.cache` | Cache directory path |
| `DEBUG_MODE` | `false` | Show raw VLM responses |
| `MAX_IMAGE_SIZE` | `1024` | Max image dimension (px) before resize |
| `TEXT_TEMPERATURE` | `0.0` | Text model temperature |
| `VISION_TEMPERATURE` | `0.0` | Vision model temperature |

---

## Usage

### Production (full dataset)

```bash
python main.py
# Reads:  dataset/claims.csv
# Writes: output.csv (incremental, one row per claim)
```

### Evaluation (sample claims)

```bash
python evaluation/main.py
# Reads:  dataset/sample_claims.csv
# Writes: evaluation_report.json, operational_report.json
```

### Interactive CLI

```bash
python cli.py               # Interactive mode
python cli.py -c 0          # Process claim index 0
python cli.py -c user_001   # Process by user_id
python cli.py -s -c 0       # Compare sample claim against expected
python cli.py --cache       # Enable caching
python cli.py --debug       # Show raw VLM output
```

### CLI Commands

```
list                     Show all available claims
load  <user_id|index>    Load a claim
sample <user_id|index>   Load a sample claim (with expected output)
run                      Run the pipeline on loaded claim
show                     Display loaded claim details
result                   Show last pipeline result
cache [on|off]           Toggle caching
debug [on|off]           Toggle debug mode
clear-cache              Erase cached analyses
help                     Show commands
quit                     Exit
```

---

## Models

### LLM Models

| Model | Usage | Provider |
|---|---|---|
| `meta/llama-3.3-70b-instruct` | Text tasks (parsing, fusion, risk) | NVIDIA NIM |
| `meta/llama-3.2-11b-vision-instruct` | Image analysis | NVIDIA NIM |

### Structured Output Schemas

| Schema | Used By | Fields |
|---|---|---|
| `ParsedClaim` | parse_claim | sub_claims, manipulation_attempt, languages_detected |
| `VLMOutput` | image_analyzer | object_present, issue_detected, damage_visible, confidence, etc. |
| `MergerResult` | merger | primary_claim_status, primary_issue_type, supporting_image_ids |
| `RiskResult` | risk | risk_flags, severity, manual_review_needed |
| `OutputRow` | format_output | All CSV output fields |

---

## Dependencies

```
langchain-core
langchain-nvidia-ai-endpoints
langgraph
pydantic
python-dotenv
Pillow
```

---

## Error Handling

Every pipeline stage has a conditional gate:

- **Normal flow**: node completes → checks `has_blocking_error` → proceeds to next node
- **Error flow**: node sets `has_blocking_error=True` → routes to `error_handler` → produces safe fallback output with `manual_review_required` flag

Error severity levels:
- `warning` — non-blocking, logged but pipeline continues
- `error` — blocking, pipeline stops
- `critical` — blocking, pipeline stops immediately

---

## Caching

When `CACHE_ENABLED=true`, image analysis results are cached to `.cache/image_analysis_cache.json`.

- Keys: SHA-256 hash of sorted image paths + claim context
- Reduces duplicate VLM calls for re-run scenarios
- Per-image caching with raw response storage
- Clear via CLI: `clear-cache` command
