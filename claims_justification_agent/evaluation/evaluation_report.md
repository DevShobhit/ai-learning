# Operational Analysis

## Pipeline Model Calls

### Per-Claim Breakdown

| Stage | Model | Calls per Claim |
|-------|-------|-----------------|
| `parse_claim` | Llama 3.3 70B (text) | 1 |
| `analyze_images` | Llama 3.2 11B Vision | N (1 per image) |
| `check_evidence` | — (deterministic) | 0 |
| `merger` | Llama 3.3 70B (text) | 1 |
| `risk` | Llama 3.3 70B (text) | 1 |
| `format_output` | — (deterministic) | 0 |

### Sample Set (20 claims, 29 images)

| Call Type | Count |
|-----------|-------|
| Text LLM calls | 60 (20 claims × 3 stages) |
| Vision LLM calls | 29 (1 per image) |
| **Total API calls** | **89** |

### Test Set (44 claims, 82 images)

| Call Type | Count |
|-----------|-------|
| Text LLM calls | 132 (44 claims × 3 stages) |
| Vision LLM calls | 82 (1 per image) |
| **Total API calls** | **214** |

---

## Token Usage Estimates

### Per-Stage Token Averages

| Stage | Input Tokens | Output Tokens | Notes |
|-------|-------------|---------------|-------|
| `parse_claim` | ~1,000 | ~150 | System prompt (~600) + conversation (~400) |
| `merger` | ~3,000 | ~500 | System prompt (~1,500) + analyses + history + context |
| `risk` | ~1,500 | ~200 | System prompt (~800) + merger result + analyses |
| `analyze_images` (per image) | ~1,500 | ~400 | System prompt (~900) + image tokens (~500) + user msg (~100) |

### Sample Set Totals

| Category | Input Tokens | Output Tokens |
|----------|-------------|---------------|
| Text LLM (60 calls) | ~330,000 | ~51,000 |
| Vision LLM (29 calls) | ~43,500 | ~11,600 |
| **Total** | **~373,500** | **~62,600** |

### Test Set Totals

| Category | Input Tokens | Output Tokens |
|----------|-------------|---------------|
| Text LLM (132 calls) | ~732,000 | ~112,200 |
| Vision LLM (82 calls) | ~123,000 | ~32,800 |
| **Total** | **~855,000** | **~145,000** |

---

## Cost Estimates

### Pricing Assumptions

| Model | Input (per 1M tokens) | Output (per 1M tokens) | Source |
|-------|----------------------|------------------------|--------|
| Llama 3.3 70B (text) | $0.20 | $0.60 | NVIDIA NIM hosted endpoint estimate |
| Llama 3.2 11B Vision | $0.25 | $0.25 | NVIDIA NIM hosted endpoint estimate |

> Note: NVIDIA NIM offers free developer credits for prototyping. Pricing
> above reflects approximate hosted NIM pay-as-you-go rates. Actual costs
> depend on negotiated contracts, volume, and deployment tier.

### Sample Set Cost

| Component | Input Cost | Output Cost | Total |
|-----------|-----------|-------------|-------|
| Text LLM (330K in / 51K out) | $0.066 | $0.031 | $0.097 |
| Vision LLM (43.5K in / 11.6K out) | $0.011 | $0.003 | $0.014 |
| **Total** | | | **~$0.11** |

### Test Set Cost

| Component | Input Cost | Output Cost | Total |
|-----------|-----------|-------------|-------|
| Text LLM (732K in / 112K out) | $0.146 | $0.067 | $0.213 |
| Vision LLM (123K in / 32.8K out) | $0.031 | $0.008 | $0.039 |
| **Total** | | | **~$0.25** |

---

## Latency / Runtime Estimates

### Per-Claim Latency

| Component | Estimated Latency |
|-----------|------------------|
| Text LLM: `parse_claim` | ~2–4s |
| Text LLM: `merger` | ~4–8s |
| Text LLM: `risk` | ~2–4s |
| Vision LLM: `analyze_images` (per image) | ~2–5s |
| Inter-image delay (`VLM_DELAY=1.0s`) | 1s per additional image |
| Deterministic nodes (batch, evidence, format) | <0.1s each |
| **Typical per-claim total** | **~10–25s** (varies by image count) |

### Sample Set Runtime

| Metric | Estimate |
|--------|----------|
| Average per claim | ~15s |
| Total (20 claims, sequential) | ~5 minutes |
| With inter-image delays | ~5.5 minutes |

### Test Set Runtime

| Metric | Estimate |
|--------|----------|
| Average per claim | ~15s |
| Total (44 claims, sequential) | ~11 minutes |
| With inter-image delays | ~12.5 minutes |

---

## Rate Limits, Batching, Throttling & Retry Strategy

### NVIDIA NIM Rate Limits

- **Free tier**: ~40 requests/minute per model
- **Text model**: 132 calls for test set — well within limits at ~40 RPM
- **Vision model**: 82 calls for test set — approaches limits at higher throughput

### Throttling Strategy

| Mechanism | Implementation |
|-----------|---------------|
| **Inter-image delay** | `VLM_DELAY=1.0s` between consecutive VLM calls (configurable via env var) prevents burst throttling on the vision model |
| **Sequential processing** | Claims processed one-at-a-time; no parallel claim processing |
| **No batching** | Each image is a separate VLM call (not batched) — necessary for structured JSON output per image |

### Caching Strategy

| Feature | Detail |
|---------|--------|
| **Per-image cache** | SHA-256 hash of `(image_path, claim_object, claimed_issues, claimed_parts)` as cache key |
| **Cache location** | `.cache/image_analysis_cache.json` (file-based, single-process) |
| **Cache scope** | Vision model results only; text LLM results are not cached |
| **Cache hit benefit** | Skips VLM call entirely — saves ~2–5s and ~1,500 input tokens per hit |
| **Cache disabled by default** | Set `CACHE_ENABLED=true` to enable |

### Retry Strategy

| Parameter | Value |
|-----------|-------|
| `MAX_RETRIES` | 3 |
| Backoff | Exponential (handled by LangChain NVIDIA integration) |
| Retryable errors | HTTP 429 (rate limit), 500+ (server errors), timeout |
| `REQUEST_TIMEOUT` | 120 seconds |
| Error handling | Pipeline-level error nodes catch failures per stage; blocking errors divert to `error_handler` node which produces a safe-fallback output with `manual_review_required` flag |

### Pipeline Error Resilience

```
parse_claim ──► analyze_images ──► batch_images ──► check_evidence ──► merger ──► risk ──► format_output
     │                │                                                      │          │
     ▼                ▼                                                      ▼          ▼
  error_handler ◄─────┘                                                      └──────────┘
```

- Every node has a conditional gate: if `has_blocking_error=True`, the pipeline diverts to `error_handler`
- `error_handler` produces a fallback `OutputRow` with `claim_status=not_enough_information` and `manual_review_required` risk flag
- Individual image failures do not block the entire claim — other images continue processing
- LLM parse failures trigger a 3-tier fallback: structured output → PydanticOutputParser → keyword extraction

### TPM/RPM Considerations

| Model | Estimated RPM Used | Headroom at 40 RPM |
|-------|-------------------|-------------------|
| Text (Llama 3.3 70B) | ~3 RPM (132 calls / ~44 min) | 37 RPM available |
| Vision (Llama 3.2 11B) | ~6 RPM (82 calls / ~14 min) | 34 RPM available |

Both models operate well within NVIDIA NIM free-tier rate limits for this dataset size. For production workloads processing hundreds of claims per minute, consider:
- Increasing `VLM_DELAY` to 2–3s for vision calls
- Implementing a token-bucket rate limiter
- Using the NVIDIA NIM batch API if available for the text model stages
- Upgrading to a paid NIM tier for higher RPM limits
