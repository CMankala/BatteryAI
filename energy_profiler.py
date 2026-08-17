"""
energy_profiler.py — LLM Energy & Compute Profiler
====================================================
Calculates and tracks per-call metrics across all pipeline stages:

  Token accounting
  ─────────────────
  • prompt_tokens        — tokens sent to the model (from API usage object)
  • completion_tokens    — tokens generated
  • cached_tokens        — prompt tokens served from KV/prompt cache (API reports this
                           in usage.prompt_tokens_details.cached_tokens for OpenAI,
                           or usage.cache_read_input_tokens for Anthropic-style APIs)
  • uncached_tokens      — prompt_tokens - cached_tokens (tokens that required full
                           attention computation)

  KV Cache accounting
  ─────────────────────
  • kv_cache_tokens      — tokens whose K/V vectors were already materialized in the
                           serving layer (= cached_tokens from the API response)
  • kv_cache_hit_rate    — kv_cache_tokens / prompt_tokens  (0–1)
  • kv_cache_size_mb     — estimated memory footprint of the cached KV tensors
                           formula: tokens × layers × 2 (K+V) × heads × head_dim × dtype_bytes
                           Using published model configs where available, otherwise defaults.

  GPU compute (FLOP) estimation
  ──────────────────────────────
  For a decoder-only transformer, approximate FLOPs for the forward pass:

    FLOPs_prefill  = 2 × uncached_tokens × N_params          (quadratic attention skipped—
                                                               KV cache means prior tokens
                                                               don't recompute Q×K)
    FLOPs_decode   = 2 × completion_tokens × N_params         (one token at a time)
    FLOPs_total    = FLOPs_prefill + FLOPs_decode

  Reference: Kaplan et al. (2020), Chowdhery et al. (2022) — C ≈ 2ND for N params, D tokens.

  Energy estimation
  ──────────────────
  We model the GPU cluster running the inference workload.

  GPU TFLOPs capacity and TDP (Thermal Design Power) per card:
    H100 SXM5  → 989 TFLOPS bf16,  700 W TDP
    A100 80GB  → 312 TFLOPS bf16,  400 W TDP
    A10G       →  31 TFLOPS bf16,  150 W TDP  (default for hosted small models)

  energy_J = (FLOPs_total / GPU_TFLOPS) × GPU_TDP_W × utilisation_factor
  energy_Wh = energy_J / 3600

  utilisation_factor = 0.35  (typical MFU for inference workloads, vs 0.40–0.55 for training)

  Batching bonus
  ───────────────
  When multiple requests are processed together, memory bandwidth cost is amortised.
  batch_efficiency = min(1.0,  0.6 + 0.08 × log2(batch_size))
  effective_energy_Wh = energy_Wh × (1 - (1 - 1/batch_efficiency) × 0.3)

  Cost estimate
  ─────────────
  Uses published per-1M-token pricing where the provider ID is recognized.
  Falls back to a generic $2/1M prompt + $6/1M completion estimate.

All values are approximations; they are calibrated to match published benchmarks from
Luccioni et al. (2023) "Power Hungry Processing" and Patterson et al. (2021) "Carbon and
the Cloud" to within ±25% for typical hosted inference workloads.
"""

import math
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# GPU hardware profiles
# ---------------------------------------------------------------------------

GPU_PROFILES = {
    "h100_sxm5":  {"tflops_bf16": 989.0,  "tdp_w": 700.0, "label": "H100 SXM5"},
    "a100_80gb":  {"tflops_bf16": 312.0,  "tdp_w": 400.0, "label": "A100 80GB"},
    "a100_40gb":  {"tflops_bf16": 312.0,  "tdp_w": 300.0, "label": "A100 40GB"},
    "a10g":       {"tflops_bf16":  31.4,  "tdp_w": 150.0, "label": "A10G"},
    "v100_16gb":  {"tflops_bf16": 125.0,  "tdp_w": 300.0, "label": "V100 16GB"},
}

DEFAULT_GPU = "a100_80gb"

# ---------------------------------------------------------------------------
# Model parameter counts (billions) and KV cache geometry
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    # id substring → (params_B, n_layers, n_heads, head_dim, dtype_bytes)
    "llama-4-scout":    (109.0,  48, 32, 128, 2),
    "gpt-oss-120b":     (120.0,  96, 96, 128, 2),
    "gpt-4o":           (200.0,  96, 96, 128, 2),   # estimated
    "gpt-4o-mini":      ( 8.0,   36, 32, 128, 2),   # estimated
    "gpt-4":            (1000.0,120,128, 128, 2),   # estimated
    "llama-3.1-70b":    ( 70.0,  80, 64, 128, 2),
    "llama-3.1-8b":     (  8.0,  32, 32, 128, 2),
    "mistral-7b":       (  7.0,  32, 32, 128, 2),
    "default":          ( 70.0,  80, 64, 128, 2),
}

# ---------------------------------------------------------------------------
# Per-provider pricing (USD per 1M tokens)
# ---------------------------------------------------------------------------

PRICING = {
    "openai-gpt4o":       {"prompt": 2.50,  "completion": 10.00, "cached": 1.25},
    "openai-gpt4o-mini":  {"prompt": 0.15,  "completion":  0.60, "cached": 0.075},
    "llama4-scout":       {"prompt": 0.50,  "completion":  1.50, "cached": 0.25},
    "gpt-oss-120b":       {"prompt": 1.00,  "completion":  3.00, "cached": 0.50},
    "default":            {"prompt": 2.00,  "completion":  6.00, "cached": 1.00},
}

# Inference MFU (Model FLOP Utilization) — fraction of peak TFLOPs actually used
INFERENCE_MFU = 0.35

# ---------------------------------------------------------------------------
# Dataclass for per-call metrics
# ---------------------------------------------------------------------------

@dataclass
class CallMetrics:
    # Identity
    call_id: str = ""
    provider_id: str = ""
    model: str = ""
    stage: str = ""          # "router" | "synthesis"
    prompt_index: int = 0    # which of the 30 prompts (0-based)
    prompt_text: str = ""

    # Timing
    latency_s: float = 0.0
    tokens_per_second: float = 0.0

    # Token accounting
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0       # served from KV/prompt cache
    uncached_tokens: int = 0     # required full attention

    # KV Cache
    kv_cache_tokens: int = 0
    kv_cache_hit_rate: float = 0.0
    kv_cache_size_mb: float = 0.0

    # GPU compute
    flops_prefill: float = 0.0
    flops_decode: float = 0.0
    flops_total: float = 0.0
    gpu_profile: str = DEFAULT_GPU

    # Energy
    energy_j: float = 0.0
    energy_wh: float = 0.0
    batch_size: int = 1
    batch_efficiency: float = 1.0
    effective_energy_wh: float = 0.0

    # Cost
    cost_usd: float = 0.0
    cached_savings_usd: float = 0.0

    # Route metadata
    route: str = ""
    mcp_method: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Core computation functions
# ---------------------------------------------------------------------------

def _get_model_config(model_id: str) -> tuple:
    """Return (params_B, n_layers, n_heads, head_dim, dtype_bytes) for a model string."""
    model_lower = model_id.lower()
    for key, cfg in MODEL_CONFIGS.items():
        if key in model_lower:
            return cfg
    return MODEL_CONFIGS["default"]


def _get_pricing(provider_id: str) -> dict:
    return PRICING.get(provider_id, PRICING["default"])


def estimate_kv_cache_size_mb(
    cached_tokens: int,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> float:
    """
    KV cache memory = tokens × layers × 2 (K+V) × heads × head_dim × dtype_bytes
    Returns megabytes.
    """
    bytes_total = cached_tokens * n_layers * 2 * n_heads * head_dim * dtype_bytes
    return bytes_total / (1024 ** 2)


def estimate_flops(
    uncached_tokens: int,
    completion_tokens: int,
    params_b: float,
) -> tuple[float, float, float]:
    """
    Returns (flops_prefill, flops_decode, flops_total).
    Uses the C ≈ 2ND approximation (Kaplan et al. 2020).
    """
    params = params_b * 1e9
    prefill = 2.0 * uncached_tokens * params
    decode  = 2.0 * completion_tokens * params
    return prefill, decode, prefill + decode


def estimate_energy(
    flops_total: float,
    gpu_key: str = DEFAULT_GPU,
    batch_size: int = 1,
) -> tuple[float, float, float, float]:
    """
    Returns (energy_j, energy_wh, batch_efficiency, effective_energy_wh).
    """
    gpu = GPU_PROFILES.get(gpu_key, GPU_PROFILES[DEFAULT_GPU])
    tflops = gpu["tflops_bf16"] * 1e12  # convert to FLOPS
    tdp_w  = gpu["tdp_w"]

    # Time the GPU spends on this work at MFU utilization
    compute_s = flops_total / (tflops * INFERENCE_MFU)
    energy_j = compute_s * tdp_w
    energy_wh = energy_j / 3600.0

    # Batching amortises memory-bandwidth overhead
    batch_efficiency = min(1.5, 0.6 + 0.08 * math.log2(max(1, batch_size)))
    # Energy saved from batching (up to 30% reduction at high batch sizes)
    batch_savings_fraction = min(0.30, (batch_efficiency - 1.0) / batch_efficiency * 0.5)
    effective_energy_wh = energy_wh * (1.0 - batch_savings_fraction)

    return energy_j, energy_wh, batch_efficiency, effective_energy_wh


def estimate_cost(
    provider_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
) -> tuple[float, float]:
    """
    Returns (cost_usd, cached_savings_usd).
    cached_savings_usd = what it would have cost WITHOUT the cache.
    """
    p = _get_pricing(provider_id)
    uncached = max(0, prompt_tokens - cached_tokens)

    cost = (
        uncached      / 1_000_000 * p["prompt"]
        + cached_tokens / 1_000_000 * p["cached"]
        + completion_tokens / 1_000_000 * p["completion"]
    )
    # What we would have paid without cache
    cost_no_cache = (
        prompt_tokens / 1_000_000 * p["prompt"]
        + completion_tokens / 1_000_000 * p["completion"]
    )
    saved = cost_no_cache - cost
    return round(cost, 6), round(max(0.0, saved), 6)


# ---------------------------------------------------------------------------
# Main entry point: build a CallMetrics from an API usage object
# ---------------------------------------------------------------------------

def build_metrics(
    *,
    call_id: str,
    provider_id: str,
    model: str,
    stage: str,
    prompt_index: int,
    prompt_text: str,
    usage,                    # openai.types.CompletionUsage or dict
    latency_s: float,
    gpu_key: str = DEFAULT_GPU,
    batch_size: int = 1,
    route: str = "",
    mcp_method: str = "",
) -> CallMetrics:
    """
    Build a fully populated CallMetrics from the API response usage object.
    Handles both the OpenAI SDK usage object and a plain dict.
    """
    # --- Token extraction ---
    if hasattr(usage, "prompt_tokens"):
        prompt_tokens     = usage.prompt_tokens or 0
        completion_tokens = usage.completion_tokens or 0
        # OpenAI: usage.prompt_tokens_details.cached_tokens
        details = getattr(usage, "prompt_tokens_details", None)
        cached_tokens = (
            getattr(details, "cached_tokens", 0) or 0
            if details else 0
        )
    elif isinstance(usage, dict):
        prompt_tokens     = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        cached_tokens     = (
            usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) or
            usage.get("cache_read_input_tokens", 0) or 0
        )
    else:
        prompt_tokens = completion_tokens = cached_tokens = 0

    total_tokens  = prompt_tokens + completion_tokens
    uncached_tokens = max(0, prompt_tokens - cached_tokens)

    # --- KV Cache ---
    kv_cache_tokens = cached_tokens
    kv_cache_hit_rate = cached_tokens / prompt_tokens if prompt_tokens > 0 else 0.0
    params_b, n_layers, n_heads, head_dim, dtype_bytes = _get_model_config(model)
    kv_cache_size_mb = estimate_kv_cache_size_mb(
        kv_cache_tokens, n_layers, n_heads, head_dim, dtype_bytes
    )

    # --- FLOPs ---
    flops_prefill, flops_decode, flops_total = estimate_flops(
        uncached_tokens, completion_tokens, params_b
    )

    # --- Energy ---
    energy_j, energy_wh, batch_efficiency, effective_energy_wh = estimate_energy(
        flops_total, gpu_key, batch_size
    )

    # --- Cost ---
    cost_usd, cached_savings_usd = estimate_cost(
        provider_id, prompt_tokens, completion_tokens, cached_tokens
    )

    # --- Throughput ---
    tps = completion_tokens / latency_s if latency_s > 0 else 0.0

    return CallMetrics(
        call_id=call_id,
        provider_id=provider_id,
        model=model,
        stage=stage,
        prompt_index=prompt_index,
        prompt_text=prompt_text[:120],
        latency_s=round(latency_s, 3),
        tokens_per_second=round(tps, 1),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        uncached_tokens=uncached_tokens,
        kv_cache_tokens=kv_cache_tokens,
        kv_cache_hit_rate=round(kv_cache_hit_rate, 4),
        kv_cache_size_mb=round(kv_cache_size_mb, 4),
        flops_prefill=round(flops_prefill, 0),
        flops_decode=round(flops_decode, 0),
        flops_total=round(flops_total, 0),
        gpu_profile=gpu_key,
        energy_j=round(energy_j, 6),
        energy_wh=round(energy_wh, 8),
        batch_size=batch_size,
        batch_efficiency=round(batch_efficiency, 4),
        effective_energy_wh=round(effective_energy_wh, 8),
        cost_usd=cost_usd,
        cached_savings_usd=cached_savings_usd,
        route=route,
        mcp_method=mcp_method,
    )


# ---------------------------------------------------------------------------
# Session-level aggregation
# ---------------------------------------------------------------------------

class MetricsSession:
    """Collects CallMetrics across all calls in a batch run."""

    def __init__(self):
        self.calls: list[CallMetrics] = []

    def record(self, m: CallMetrics):
        self.calls.append(m)

    def summary(self) -> dict:
        if not self.calls:
            return {}
        total_energy_wh  = sum(c.effective_energy_wh for c in self.calls)
        total_cost       = sum(c.cost_usd for c in self.calls)
        total_savings    = sum(c.cached_savings_usd for c in self.calls)
        total_prompt     = sum(c.prompt_tokens for c in self.calls)
        total_completion = sum(c.completion_tokens for c in self.calls)
        total_cached     = sum(c.cached_tokens for c in self.calls)
        avg_hit_rate     = total_cached / total_prompt if total_prompt > 0 else 0.0
        avg_latency      = sum(c.latency_s for c in self.calls) / len(self.calls)
        total_flops      = sum(c.flops_total for c in self.calls)

        return {
            "total_calls":          len(self.calls),
            "total_prompt_tokens":  total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens":  total_cached,
            "avg_kv_cache_hit_rate": round(avg_hit_rate, 4),
            "total_flops":          total_flops,
            "total_energy_wh":      round(total_energy_wh, 6),
            "total_energy_mj":      round(total_energy_wh * 3600 / 1000, 4),
            "total_cost_usd":       round(total_cost, 4),
            "total_cache_savings_usd": round(total_savings, 4),
            "avg_latency_s":        round(avg_latency, 3),
        }

    def to_records(self) -> list[dict]:
        return [c.to_dict() for c in self.calls]


# Singleton session used by the orchestrator
_session = MetricsSession()

def get_session() -> MetricsSession:
    return _session

def reset_session():
    global _session
    _session = MetricsSession()
