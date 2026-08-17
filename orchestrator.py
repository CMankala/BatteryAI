"""
orchestrator.py — Multi-LLM, Multi-MCP Orchestration Engine
=============================================================
Deployment target: Jetstream2 Instance (direct — no SSH tunnel)

LLM stack (Jetstream-native):
  Router:    llama-4-scout  @ llm.jetstream-cloud.org/llama-4-scout/v1
  Synthesis: gpt-oss-120b   @ llm.jetstream-cloud.org/gpt-oss-120b/v1

All LLM calls use the OpenAI-compatible SDK against Jetstream endpoints
directly — no OpenAI API key needed, no tunnel required.
"""

import os
import sys
import json
import subprocess
import threading
import time
import uuid
import numpy as np
import faiss
from typing import Optional
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from energy_profiler import build_metrics, get_session, CallMetrics, DEFAULT_GPU

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

JETSTREAM_BASE = "https://llm.jetstream-cloud.org"
CHUNK_DIR      = "chunks"
INDEX_FILE     = "ev_batt_index.faiss"
TOP_K_RAG      = 3

# ---------------------------------------------------------------------------
# LLM chains — Jetstream only (both models on the same inference cluster)
# ---------------------------------------------------------------------------

LLM_ROUTER_CHAIN = [
    {
        "id":          "jetstream-llama-4-scout",
        "base_url":    f"{JETSTREAM_BASE}/llama-4-scout/v1",
        "model":       "llama-4-scout",
        "api_key_env": "JETSTREAM_API_KEY",
        "temperature": 0.0,
        "role":        "router",
    },
]

LLM_SYNTHESIS_CHAIN = [
    {
        "id":          "jetstream-gpt-oss-120b",
        "base_url":    f"{JETSTREAM_BASE}/gpt-oss-120b/v1",
        "model":       "gpt-oss-120b",
        "api_key_env": "JETSTREAM_API_KEY",
        "temperature": 0.2,
        "role":        "synthesis",
    },
]

# ---------------------------------------------------------------------------
# MCP server registry
# ---------------------------------------------------------------------------

MCP_REGISTRY = [
    {
        "id":     "battery-calc",
        "script": "mcp_server.py",
        "methods": [
            "calculate_battery_degradation",
            "query_maintenance_inventory",
            "get_cycle_life_projection",
            "classify_degradation_mode",
        ],
        "description": "Electrochemical aging model + maintenance inventory",
    },
    {
        "id":     "thermal-model",
        "script": "mcp_thermal_server.py",
        "methods": [
            "estimate_thermal_runaway_risk",
            "calculate_cooling_capacity",
        ],
        "description": "Thermal management and safety risk assessment",
    },
]

# ---------------------------------------------------------------------------
# Lazy embedder + FAISS index
# ---------------------------------------------------------------------------

_embedder    = None
_faiss_index = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print("[EMBED] Loading BAAI/bge-base-en-v1.5 ...")
        _embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
        print("[EMBED] Ready.")
    return _embedder


def get_faiss_index():
    global _faiss_index
    if _faiss_index is None:
        if os.path.exists(INDEX_FILE):
            _faiss_index = faiss.read_index(INDEX_FILE)
            print(f"[FAISS] Loaded — {_faiss_index.ntotal} vectors.")
        else:
            dim          = get_embedder().get_sentence_embedding_dimension()
            _faiss_index = faiss.IndexFlatIP(dim)
            print("[FAISS] No index — RAG unavailable until ingest.sh is run.")
    return _faiss_index

# ---------------------------------------------------------------------------
# LLM client helpers
# ---------------------------------------------------------------------------

def _build_client(provider: dict) -> Optional[OpenAI]:
    """Return an OpenAI-compatible client or None if key is missing."""
    key = os.environ.get(provider["api_key_env"], "").strip()
    if not key:
        print(f"[SKIP] {provider['id']}: {provider['api_key_env']} not set")
        return None
    try:
        return OpenAI(base_url=provider["base_url"], api_key=key)
    except Exception as exc:
        print(f"[INIT ERR] {provider['id']}: {exc}")
        return None


def call_llm_chain(
    chain: list,
    messages: list,
    stage: str = "unknown",
    prompt_index: int = 0,
    prompt_text: str = "",
    batch_size: int = 1,
    route: str = "",
    mcp_method: str = "",
    event_cb=None,
) -> tuple:
    """
    Iterate provider chain until one succeeds.
    Returns (provider_id, completion_obj, CallMetrics | None).
    Raises RuntimeError when all fail.
    """
    errors   = []
    last_err = None

    for provider in chain:
        client = _build_client(provider)
        if client is None:
            errors.append(f"{provider['id']}: key not set")
            continue

        t0 = time.perf_counter()
        try:
            print(f"[LLM] → {provider['id']} ({provider['model']}) stage={stage}")
            resp    = client.chat.completions.create(
                model=provider["model"],
                messages=messages,
                temperature=provider.get("temperature", 0.2),
            )
            latency = time.perf_counter() - t0
            print(f"[LLM] ✓ {provider['id']}  {latency:.2f}s")

            usage   = getattr(resp, "usage", None)
            metrics = None
            if usage is not None:
                metrics = build_metrics(
                    call_id=str(uuid.uuid4())[:8],
                    provider_id=provider["id"],
                    model=provider["model"],
                    stage=stage,
                    prompt_index=prompt_index,
                    prompt_text=prompt_text,
                    usage=usage,
                    latency_s=latency,
                    gpu_key=DEFAULT_GPU,
                    batch_size=batch_size,
                    route=route,
                    mcp_method=mcp_method,
                )
                get_session().record(metrics)
                if event_cb:
                    event_cb("metrics", json.dumps(metrics.to_dict()))

            if event_cb:
                event_cb(f"{stage}_provider", f"Used: {provider['id']}")

            return provider["id"], resp, metrics

        except Exception as exc:
            msg = str(exc)
            print(f"[LLM] ✗ {provider['id']}: {msg}")
            errors.append(f"{provider['id']}: {msg}")
            last_err = exc

    raise RuntimeError(
        f"All LLM providers exhausted (stage={stage}).\n"
        + "\n".join(f"  • {e}" for e in errors)
        + "\n\nCheck:\n"
        "  • JETSTREAM_API_KEY is correct in .env\n"
        "  • This machine is on the Jetstream2 / IU Research Cloud network\n"
        "  • curl https://llm.jetstream-cloud.org/gpt-oss-120b/v1/models"
    )

# ---------------------------------------------------------------------------
# Persistent MCP process pool
# ---------------------------------------------------------------------------

class MCPProcessPool:
    def __init__(self):
        self._procs: dict = {}
        self._locks: dict = {}

    def _start(self, cfg: dict):
        sid    = cfg["id"]
        script = cfg["script"]
        if not os.path.exists(script):
            print(f"[MCP] Script not found: {script} — '{sid}' unavailable")
            return
        proc = subprocess.Popen(
            [sys.executable, script],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self._procs[sid] = proc
        self._locks[sid] = threading.Lock()
        print(f"[MCP] Started '{sid}' (pid {proc.pid})")

    def start_all(self):
        for cfg in MCP_REGISTRY:
            self._start(cfg)

    def call(self, server_id: str, method: str, params: dict) -> dict:
        if server_id not in self._procs:
            return {"error": f"Server '{server_id}' not in pool"}
        proc = self._procs[server_id]
        if proc.poll() is not None:
            return {"error": f"Server '{server_id}' has exited"}
        payload = json.dumps({
            "jsonrpc": "2.0", "method": method,
            "params": params, "id": 1,
        })
        with self._locks[server_id]:
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline()).get("result", {})
            except Exception as exc:
                return {"error": str(exc)}

    def shutdown(self):
        for sid, proc in self._procs.items():
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
        print("[MCP] All servers shut down.")


mcp_pool = MCPProcessPool()


def resolve_mcp_server(method: str) -> Optional[str]:
    for cfg in MCP_REGISTRY:
        if method in cfg.get("methods", []):
            return cfg["id"]
    return None

# ---------------------------------------------------------------------------
# Semantic RAG
# ---------------------------------------------------------------------------

def run_semantic_rag(query: str, k: int = TOP_K_RAG) -> Optional[str]:
    try:
        idx = get_faiss_index()
        if idx.ntotal == 0:
            return None
        qvec = get_embedder().encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        _, I = idx.search(qvec, k)
        blocks = []
        for i in I[0]:
            if i < 0:
                continue
            p = os.path.join(CHUNK_DIR, f"chunk_{i:06d}.txt")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    blocks.append(f.read())
        return "\n\n---\n\n".join(blocks) if blocks else None
    except Exception as exc:
        print(f"[RAG] Error: {exc}")
        return None

# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

ROUTER_SYSTEM = (
    "You are a JSON-only routing engine. Output ONE raw JSON object, no markdown.\n"
    'Schema: {"route":"MCP_TOOL|RAG|HYBRID|PASSTHROUGH",'
    '"method":"<mcp_method_or_null>","extracted_parameters":{}}\n\n'
    "Routes:\n"
    "  MCP_TOOL    — deterministic calculation with explicit numeric params\n"
    "  RAG         — domain knowledge / general question\n"
    "  HYBRID      — needs both calculation AND document context\n"
    "  PASSTHROUGH — simple conversational; no tools needed\n\n"
    "MCP methods: calculate_battery_degradation, query_maintenance_inventory, "
    "estimate_thermal_runaway_risk, get_cycle_life_projection, classify_degradation_mode"
)


def route_query(query: str, prompt_index: int = 0, event_cb=None) -> dict:
    messages = [
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user",   "content": query},
    ]
    try:
        pid, resp, _ = call_llm_chain(
            LLM_ROUTER_CHAIN, messages,
            stage="router", prompt_index=prompt_index,
            prompt_text=query, event_cb=event_cb,
        )
        raw = resp.choices[0].message.content.strip()
        if event_cb:
            event_cb("router", f"Router: {pid}")
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e > s:
            return json.loads(raw[s:e + 1])
    except (RuntimeError, Exception) as exc:
        if event_cb:
            event_cb("error", str(exc))
    return {"route": "RAG", "method": None, "extracted_parameters": {}}

# ---------------------------------------------------------------------------
# Parameter coercion
# ---------------------------------------------------------------------------

_PARAM_DEFAULTS = {
    "calculate_battery_degradation": {
        "nominal_capacity_ah": 80.0,
        "current_internal_resistance_mohm": 28.0,
        "total_charge_cycles": 950,
    },
    "estimate_thermal_runaway_risk": {
        "cell_temperature_c": 35.0,
        "soc_pct": 80.0,
        "ambient_temperature_c": 25.0,
    },
    "get_cycle_life_projection": {
        "nominal_capacity_ah": 80.0,
        "current_soh_pct": 90.0,
        "average_dod_pct": 80.0,
        "cycles_per_year": 365,
    },
    "classify_degradation_mode": {
        "capacity_fade_fraction": 0.1,
        "resistance_rise_fraction": 0.15,
        "cycle_count": 500,
    },
    "query_maintenance_inventory":  {"part_id": ""},
    "calculate_cooling_capacity":
        {"heat_dissipation_w": 500.0, "coolant_flow_rate_lpm": 10.0},
}


def _coerce(raw: dict, method: str) -> dict:
    base   = _PARAM_DEFAULTS.get(method, {})
    merged = dict(base)
    for k, v in base.items():
        if k in raw:
            try:
                merged[k] = type(v)(raw[k])
            except (TypeError, ValueError):
                pass
    return merged

# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

SYNTHESIS_SYSTEM = (
    "You are an expert EV battery systems engineer and knowledgeable general assistant. "
    "When tool results are provided, interpret them precisely — never alter the numbers. "
    "When document context is provided, cite relevant facts. "
    "For questions beyond the context, answer from your own knowledge. "
    "Be concise, accurate, and professional."
)


def synthesize(
    query: str,
    tool_result: Optional[dict],
    rag_context: Optional[str],
    prompt_index: int = 0,
    route: str = "",
    mcp_method: str = "",
    event_cb=None,
) -> tuple:
    if tool_result and rag_context:
        content = (
            f"Tool result:\n{json.dumps(tool_result, indent=2)}\n\n"
            f"Document context:\n{rag_context}\n\nQuestion: {query}"
        )
    elif tool_result:
        content = (
            f"Tool result:\n{json.dumps(tool_result, indent=2)}\n\n"
            f"Question: {query}"
        )
    elif rag_context:
        content = f"Document context:\n{rag_context}\n\nQuestion: {query}"
    else:
        content = query

    messages = [
        {"role": "system", "content": SYNTHESIS_SYSTEM},
        {"role": "user",   "content": content},
    ]

    try:
        pid, resp, metrics = call_llm_chain(
            LLM_SYNTHESIS_CHAIN, messages,
            stage="synthesis", prompt_index=prompt_index,
            prompt_text=query, route=route,
            mcp_method=mcp_method, event_cb=event_cb,
        )
        if event_cb:
            event_cb("synthesis_model", f"Synthesis: {pid}")
        return resp.choices[0].message.content, metrics
    except RuntimeError as exc:
        return f"[SYNTHESIS FAILED] {exc}", None

# ---------------------------------------------------------------------------
# Main pipeline (used by api_server.py)
# ---------------------------------------------------------------------------

def execute_pipeline(
    query: str,
    prompt_index: int = 0,
    event_cb=None,
) -> tuple:
    """Returns (answer: str, call_metrics: list[CallMetrics])."""
    call_metrics = []

    def emit(stage, msg):
        if event_cb:
            event_cb(stage, msg)
        print(f"[{stage.upper()}] {msg}")

    emit("start",   f"Query: {query[:80]}")
    emit("routing", "Classifying query via llama-4-scout ...")

    meta       = route_query(query, prompt_index=prompt_index, event_cb=event_cb)
    route      = meta.get("route", "RAG")
    method     = meta.get("method")
    raw_params = meta.get("extracted_parameters", {})
    emit("route_decision", f"Route={route}  Method={method}")

    tool_result = None
    rag_context = None

    if route in ("MCP_TOOL", "HYBRID") and method:
        sid = resolve_mcp_server(method)
        if sid:
            emit("mcp_call", f"Calling {method} on '{sid}' ...")
            params      = _coerce(raw_params, method)
            tool_result = mcp_pool.call(sid, method, params)
            emit("mcp_result", json.dumps(tool_result))
        else:
            emit("mcp_error", f"No server for '{method}'. Falling back to RAG.")
            route = "RAG"

    if route in ("RAG", "HYBRID", "PASSTHROUGH"):
        emit("rag", "Searching FAISS knowledge base ...")
        rag_context = run_semantic_rag(query)
        n = rag_context.count("---") + 1 if rag_context else 0
        emit("rag_result",
             f"{n} chunk(s) found." if n else
             "No chunks — using gpt-oss-120b model knowledge.")

    emit("synthesis", "Generating response via gpt-oss-120b ...")
    answer, syn_metrics = synthesize(
        query, tool_result, rag_context,
        prompt_index=prompt_index, route=route,
        mcp_method=method or "", event_cb=event_cb,
    )
    if syn_metrics:
        call_metrics.append(syn_metrics)

    emit("done", "Pipeline complete.")
    return answer, call_metrics

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp_pool.start_all()
    try:
        sample = (
            "Battery: 80 Ah nominal, 950 charge cycles, 28 mΩ. "
            "Calculate SoH and recommend lifecycle routing."
        )
        q      = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sample
        result, metrics = execute_pipeline(q)
        print("\n=== ANSWER ===")
        print(result)
        if metrics:
            print("\n=== METRICS ===")
            for m in metrics:
                print(f"  provider={m.provider_id}  tokens={m.total_tokens}"
                      f"  energy_wh={m.effective_energy_wh:.8f}")
    finally:
        mcp_pool.shutdown()
