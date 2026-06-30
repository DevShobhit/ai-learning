# Evaluation

This folder contains the evaluation system for the claim verification pipeline.

## Contents

| File | Purpose |
|---|---|
| `main.py` | Entry point — runs pipeline on `sample_claims.csv`, compares against expected outputs, generates accuracy report + operational analysis |
| `evaluator.py` | `OperationalAnalyzer` class — cost estimation, latency profiling, pipeline health metrics |
| `README.md` | This file |

## Running Evaluation

```bash
# From the code/ directory
python evaluation/main.py

# With debug output (shows raw VLM responses)
python evaluation/main.py --debug

# Custom output path
python evaluation/main.py -o my_report.json
```

Requires `NVIDIA_API_KEY` environment variable to be set.

## What It Measures

### Accuracy Metrics

Compares pipeline output against expected values in `sample_claims.csv` for these fields:

| Field | Description |
|---|---|
| `claim_status` | supported / contradicted / not_enough_information |
| `issue_type` | dent, scratch, crack, etc. |
| `object_part` | rear_bumper, screen, box, etc. |
| `evidence_standard_met` | true / false |
| `severity` | none, low, medium, high, unknown |
| `risk_flags` | Semicolon-separated flags |
| `valid_image` | true / false |

### Operational Analysis

The `OperationalAnalyzer` tracks:

- **Token usage**: estimated input/output tokens for text and vision LLM calls
- **Cost projection**: based on NVIDIA API pricing per 1M tokens
- **Latency**: per-claim and per-stage latency measurements
- **Pipeline health**: success rates, cache hit rates, error distribution
- **Full dataset projection**: estimated cost and runtime for `claims.csv`

### Pricing Assumptions

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|---|---|---|
| Llama 3.3 70B (text) | $0.20 | $0.60 |
| Llama 3.2 11B Vision | $0.15 | $0.15 |

### Token Estimates Per Pipeline Stage

| Stage | Est. Input Tokens | Est. Output Tokens |
|---|---|---|
| parse_claim | ~800 | ~200 |
| merger | ~2,500 | ~600 |
| risk | ~1,500 | ~150 |
| vision (per image) | ~1,200 | ~350 |

## Output Files

After running evaluation:

| File | Contents |
|---|---|
| `evaluation_report.json` | Per-claim accuracy breakdown, field-level accuracy rates |
| `operational_report.json` | Cost estimates, latency stats, pipeline health metrics |

## Sample Report Output

```
Evaluating 20 sample claims...

Idx   User ID        Match    Latency      Status
--------------------------------------------------------------
0     user_001       YES       4523ms   OK
1     user_002       YES       6891ms   OK
2     user_004       YES       5102ms   OK
...

============================================================
  EVALUATION REPORT
============================================================
  Overall Accuracy:    15/20 (75.0%)
  Total Latency:       112450ms
  Avg Latency/Claim:   5623ms
  Blocking Errors:     2

  Field-level Accuracy:
  Field                          Accuracy     Correct/Total
  ---------------------------------------------------------------
  claim_status                   85.0%        17/20
  issue_type                     90.0%        18/20
  object_part                    90.0%        18/20
  evidence_standard_met          80.0%        16/20
  severity                       75.0%        15/20
  risk_flags                     70.0%        14/20
  valid_image                    95.0%        19/20
============================================================

============================================================
  OPERATIONAL ANALYSIS
============================================================
  --- Cost Estimate (sample: 20 claims, 35 images) ---
  Text LLM tokens:         98,000 in /  19,000 out
  Vision LLM tokens:       42,000 in /  12,250 out
  Text cost:          $0.0314
  Vision cost:        $0.0081
  Total cost:         $0.0395

  --- Latency ---
  Avg per claim:      5623ms
  P95 per claim:      8901ms

  --- Pipeline Health ---
  Total runs:         20
  Images/claim (avg): 1.8
  Cache hit rate:     0.0%
  Text LLM calls:     60
  Vision LLM calls:   35
============================================================
```

## Architecture

```
sample_claims.csv
       │
       ▼
┌──────────────────┐
│  Evaluator       │  Loads claims + expected outputs
│  (main.py)       │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  run_pipeline()  │  Same LangGraph pipeline as production
│  (graph.py)      │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Compare Output  │  Field-by-field against expected
│  vs Expected     │
└────────┬─────────┘
         │
    ┌────┴────┐
    ▼         ▼
 Accuracy   Operational
 Report     Analysis
```
