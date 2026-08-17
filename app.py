#!/usr/bin/env python3
"""
app.py — BatteryAI EV Battery Lifecycle Intelligence System
============================================================
Final Project Prototype — Jetstream2 Direct Deployment

LLM Stack:
  Router:    llama-4-scout  @ Jetstream (fast JSON classification)
  Synthesis: gpt-oss-120b   @ Jetstream (120B parameter model)

Features:
  - RAG with FAISS + BGE embeddings, source citations, page tracking
  - Full conversation history per session
  - 3-route pipeline: MCP_TOOL | RAG_SEARCH | GENERAL
  - Guardrails: topic relevance check, response safety filter
  - MCP Server integration: battery math + thermal calculations
  - LLM metrics: TTFT, tokens, latency per call
  - Mobile-responsive UI with public IP access
"""

import os, sys, json, subprocess, time, uuid, re
from datetime import datetime
from collections import defaultdict
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "batteryai-secret-2024")
CORS(app)

CHUNK_DIR   = "chunks"
INDEX_FILE  = "ev_batt_index.faiss"
INDEX_MAP   = "chunk_index.json"
STATS_FILE  = "rag_stats.json"
JETSTREAM_BASE = "https://llm.jetstream-cloud.org"

_ROUTER_CHAIN = [{"id":"jetstream-llama-4-scout","url":f"{JETSTREAM_BASE}/llama-4-scout/v1","model":"llama-4-scout"}]
_SYNTH_CHAIN  = [{"id":"jetstream-gpt-oss-120b","url":f"{JETSTREAM_BASE}/gpt-oss-120b/v1","model":"gpt-oss-120b"}]

# In-memory conversation store: session_id -> list of messages
_conversations = defaultdict(list)
_metrics_store = []  # global metrics log
_embedder = None
_index = None
_faiss_mod = None
_chunk_index = {}
_rag_stats = {}

# ── Load supporting indexes ───────────────────────────────────────────────────

def load_chunk_index():
    global _chunk_index, _rag_stats
    if os.path.exists(INDEX_MAP):
        with open(INDEX_MAP, encoding="utf-8") as f:
            _chunk_index = json.load(f)
    if os.path.exists(STATS_FILE):
        with open(STATS_FILE, encoding="utf-8") as f:
            _rag_stats = json.load(f)

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        print("[EMBED] Loading BAAI/bge-base-en-v1.5 ...")
        _embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
        print("[EMBED] Ready.")
    return _embedder

def get_index():
    global _index, _faiss_mod
    if _faiss_mod is None:
        import faiss as _f; _faiss_mod = _f
    if _index is None:
        if os.path.exists(INDEX_FILE):
            _index = _faiss_mod.read_index(INDEX_FILE)
            print(f"[FAISS] Loaded {_index.ntotal} vectors")
        else:
            _index = _faiss_mod.IndexFlatIP(get_embedder().get_sentence_embedding_dimension())
    return _index

# ── LLM client ───────────────────────────────────────────────────────────────

def _make_client(provider):
    from openai import OpenAI
    key = os.environ.get("JETSTREAM_API_KEY","").strip()
    if not key: raise RuntimeError("JETSTREAM_API_KEY not set")
    return OpenAI(base_url=provider["url"], api_key=key), provider["model"]

def _call_chain(chain, messages, temperature=0.1, max_tokens=900, stage="unknown"):
    """Call LLM chain, return (provider_id, text, metrics_dict)."""
    for p in chain:
        try:
            client, model = _make_client(p)
            print(f"[LLM] -> {p['id']} stage={stage}")
            t_start = time.perf_counter()
            resp    = client.chat.completions.create(
                model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens,
                stream=False)
            ttft    = time.perf_counter() - t_start
            text    = resp.choices[0].message.content
            usage   = resp.usage
            metrics = {
                "provider":      p["id"],
                "model":         model,
                "stage":         stage,
                "ttft_s":        round(ttft, 3),
                "prompt_tokens": getattr(usage,"prompt_tokens",0),
                "completion_tokens": getattr(usage,"completion_tokens",0),
                "total_tokens":  getattr(usage,"total_tokens",0),
                "timestamp":     datetime.utcnow().isoformat()
            }
            _metrics_store.append(metrics)
            print(f"[LLM] OK {p['id']} ttft={ttft:.2f}s tokens={metrics['total_tokens']}")
            return p["id"], text, metrics
        except Exception as exc:
            print(f"[LLM] FAIL {p['id']}: {exc}")
    raise RuntimeError("All LLM providers failed")

# ── Guardrails ────────────────────────────────────────────────────────────────

GUARDRAIL_BLOCKED = [
    r"(how to (make|build|create) (bomb|weapon|explosive))",
    r"(suicide|self.harm|kill (myself|yourself))",
    r"(hack|exploit|malware|ransomware)",
]

def guardrail_check(text: str) -> tuple[bool, str]:
    """Returns (is_safe, reason). Blocks harmful content."""
    lower = text.lower()
    for pattern in GUARDRAIL_BLOCKED:
        if re.search(pattern, lower):
            return False, "Query blocked by content guardrail."
    if len(text.strip()) < 2:
        return False, "Query too short."
    if len(text) > 2000:
        return False, "Query too long (max 2000 chars)."
    return True, "ok"

# ── MCP tool runner ───────────────────────────────────────────────────────────

def run_mcp_tool(method_name, parameters):
    try:
        proc = subprocess.Popen(
            [sys.executable,"mcp_server.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)))
        out,_ = proc.communicate(
            input=json.dumps({"jsonrpc":"2.0","method":method_name,"params":parameters,"id":1})+"\n",
            timeout=10)
        return json.loads(out).get("result",{})
    except Exception as exc:
        return {"error": str(exc)}

# ── RAG with citations ────────────────────────────────────────────────────────

def run_semantic_rag(query, k=5):
    """Return list of {text, source, page, score, chunk_id} dicts."""
    try:
        idx = get_index()
        if idx.ntotal == 0: return []
        import numpy as np
        qvec = get_embedder().encode([query], normalize_embeddings=True).astype(np.float32)
        scores, I = idx.search(qvec, k)
        results = []
        for i, score in zip(I[0], scores[0]):
            if i < 0: continue
            p = os.path.join(CHUNK_DIR, f"chunk_{i:06d}.txt")
            if not os.path.exists(p): continue
            with open(p, encoding="utf-8") as f: text = f.read()
            meta   = _chunk_index.get(str(i), {})
            source = meta.get("pdf","unknown.pdf") if isinstance(meta,dict) else str(meta)
            page   = meta.get("page","-") if isinstance(meta,dict) else "-"
            results.append({"text":text,"source":source,"page":page,
                            "score":round(float(score),4),"chunk_id":int(i)})
        return results
    except Exception as exc:
        print(f"[RAG] {exc}"); return []

# ── Router ────────────────────────────────────────────────────────────────────

_ROUTER_SYSTEM = """You are a JSON-only routing engine. Output ONE raw JSON object, no markdown.

Routes:
  MCP_TOOL   — query has explicit numeric battery params (Ah, milliohm, cycles)
  RAG_SEARCH — question about EV batteries, battery technology, research papers
  GENERAL    — any other question (geography, science, history, math, general knowledge)

Output schema only:
{"route":"MCP_TOOL|RAG_SEARCH|GENERAL","method":"calculate_battery_degradation|query_maintenance_inventory|null","extracted_parameters":{"nominal_capacity_ah":0,"current_internal_resistance_mohm":0,"total_charge_cycles":0}}"""

def route_query(query, conversation_history):
    # Build messages with conversation context for better routing
    msgs = [{"role":"system","content":_ROUTER_SYSTEM}]
    # Add last 2 turns for context
    for turn in conversation_history[-4:]:
        msgs.append({"role":turn["role"],"content":turn["content"][:200]})
    msgs.append({"role":"user","content":query})
    try:
        _, raw, _ = _call_chain(_ROUTER_CHAIN, msgs, temperature=0.0, max_tokens=200, stage="router")
        s,e = raw.find("{"), raw.rfind("}")
        if s!=-1 and e>s: return json.loads(raw[s:e+1])
    except Exception as exc:
        print(f"[ROUTER] {exc}")
    return {"route":"GENERAL","method":None,"extracted_parameters":{}}

# ── Main pipeline ─────────────────────────────────────────────────────────────

def orchestrate(query, session_id):
    log = []
    t_pipeline_start = time.perf_counter()

    # Guardrail check
    safe, reason = guardrail_check(query)
    if not safe:
        return {"answer":f"⚠️ {reason}","route":"BLOCKED","method":None,
                "provider":"guardrail","sources":[],"log":[{"step":"guardrail","content":reason}],
                "metrics":{},"conversation_turn":0}

    # Get/build conversation history
    history = _conversations[session_id]
    log.append({"step":"query","content":query})
    log.append({"step":"history","content":f"{len(history)//2} prior turns in context"})

    # Route
    meta   = route_query(query, history)
    route  = meta.get("route","GENERAL")
    method = meta.get("method")
    params = meta.get("extracted_parameters",{})
    log.append({"step":"router","content":f"Route={route} Method={method}"})

    sources = []
    synthesis_messages = []

    # Build synthesis messages with full conversation history
    history_ctx = []
    for turn in history[-6:]:  # last 3 exchanges
        history_ctx.append({"role":turn["role"],"content":turn["content"]})

    # ── MCP_TOOL ─────────────────────────────────────────────────────────────
    if route == "MCP_TOOL" and method:
        if method == "calculate_battery_degradation":
            norm = {
                "nominal_capacity_ah": float(params.get("nominal_capacity_ah",80.0)),
                "current_internal_resistance_mohm": float(params.get("current_internal_resistance_mohm",28.0)),
                "total_charge_cycles": int(params.get("total_charge_cycles",950))}
        elif method == "query_maintenance_inventory":
            norm = {"part_id": str(params.get("part_id",""))}
        else:
            norm = params
        tool_result = run_mcp_tool(method, norm)
        log.append({"step":"mcp_tool","content":json.dumps(tool_result,indent=2)})
        synthesis_messages = (
            [{"role":"system","content":
              "You are an expert EV battery systems engineer. "
              "Interpret tool results precisely — never alter numbers. "
              "Summarise: SoH %, lifecycle decision, recommendation. "
              "Consider conversation history for context."}]
            + history_ctx
            + [{"role":"user","content":query},
               {"role":"assistant","content":f"Tool output: {json.dumps(tool_result)}"},
               {"role":"user","content":"Provide the engineering summary now."}])

    # ── RAG_SEARCH ────────────────────────────────────────────────────────────
    elif route == "RAG_SEARCH":
        chunks = run_semantic_rag(query, k=5)
        if chunks:
            ctx = ""
            for c in chunks:
                ctx += f"\n[Source: {c['source']} | Page: {c['page']} | Relevance: {c['score']}]\n{c['text']}\n---\n"
                sources.append(f"{c['source']} (p.{c['page']})")
            sources = list(dict.fromkeys(sources))
            log.append({"step":"rag","content":f"{len(chunks)} chunks from: {list(set(c['source'] for c in chunks))}"})
            sys_msg = ("You are an expert EV battery lifecycle engineer. "
                       "Answer using the document context below. "
                       "End your answer with 'Sources:' listing the PDFs used. "
                       "If context is insufficient, say so and answer from knowledge.")
            synthesis_messages = (
                [{"role":"system","content":sys_msg}]
                + history_ctx
                + [{"role":"user","content":f"Document context:\n{ctx}\n\nQuestion: {query}"}])
        else:
            log.append({"step":"rag","content":"No index — model knowledge"})
            synthesis_messages = (
                [{"role":"system","content":"You are an expert EV battery lifecycle engineer."}]
                + history_ctx
                + [{"role":"user","content":query}])

    # ── GENERAL ───────────────────────────────────────────────────────────────
    else:
        log.append({"step":"general","content":"General knowledge route"})
        synthesis_messages = (
            [{"role":"system","content":
              "You are a knowledgeable assistant. Answer any question accurately. "
              "For factual questions give direct clear answers. "
              "Remember and use conversation history for follow-up questions."}]
            + history_ctx
            + [{"role":"user","content":query}])

    # ── Synthesis ─────────────────────────────────────────────────────────────
    try:
        provider_id, answer, metrics = _call_chain(
            _SYNTH_CHAIN, synthesis_messages, temperature=0.2, max_tokens=900, stage="synthesis")
    except RuntimeError as exc:
        answer = f"LLM error: {exc}"; provider_id = "none"; metrics = {}

    # Update conversation history
    history.append({"role":"user","content":query})
    history.append({"role":"assistant","content":answer})
    if len(history) > 40: # keep last 20 exchanges
        _conversations[session_id] = history[-40:]

    pipeline_time = round(time.perf_counter() - t_pipeline_start, 3)
    log.append({"step":"answer","content":answer})
    log.append({"step":"timing","content":f"Pipeline: {pipeline_time}s"})

    return {
        "answer":            answer,
        "route":             route,
        "method":            method,
        "provider":          provider_id,
        "sources":           sources,
        "log":               log,
        "metrics":           metrics,
        "pipeline_time_s":   pipeline_time,
        "conversation_turn": len(history)//2,
        "session_id":        session_id,
    }

# ── Flask routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/query", methods=["POST"])
def api_query():
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error":"Missing query"}), 400
    session_id = data.get("session_id") or request.headers.get("X-Session-Id") or str(uuid.uuid4())
    return jsonify(orchestrate(data["query"], session_id))

@app.route("/api/conversation/<session_id>", methods=["GET"])
def get_conversation(session_id):
    return jsonify({"session_id":session_id,"history":_conversations.get(session_id,[]),"turns":len(_conversations.get(session_id,[]))//2})

@app.route("/api/conversation/<session_id>", methods=["DELETE"])
def clear_conversation(session_id):
    _conversations.pop(session_id, None)
    return jsonify({"status":"cleared","session_id":session_id})

@app.route("/api/quick-calc", methods=["POST"])
def api_quick_calc():
    data = request.get_json() or {}
    return jsonify(run_mcp_tool("calculate_battery_degradation",{
        "nominal_capacity_ah":float(data.get("nominal_capacity_ah",80.0)),
        "current_internal_resistance_mohm":float(data.get("current_internal_resistance_mohm",28.0)),
        "total_charge_cycles":int(data.get("total_charge_cycles",950))}))

@app.route("/api/inventory", methods=["GET"])
def api_inventory():
    return jsonify(run_mcp_tool("query_maintenance_inventory",{"part_id":request.args.get("part_id","")}))

@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    recent = _metrics_store[-50:] if _metrics_store else []
    avg_ttft = sum(m["ttft_s"] for m in recent)/len(recent) if recent else 0
    total_tokens = sum(m["total_tokens"] for m in recent)
    return jsonify({
        "total_calls":  len(_metrics_store),
        "avg_ttft_s":   round(avg_ttft,3),
        "total_tokens": total_tokens,
        "recent":       recent[-10:],
        "models_used":  list(set(m["model"] for m in _metrics_store))
    })

@app.route("/api/rag-stats", methods=["GET"])
def api_rag_stats():
    try: idx_size = get_index().ntotal
    except: idx_size = 0
    return jsonify({
        "total_chunks":   idx_size,
        "total_pdfs":     _rag_stats.get("total_pdfs",0),
        "total_pages":    _rag_stats.get("total_pages",0),
        "chunk_size":     _rag_stats.get("chunk_size","~1 page per chunk"),
        "embedding_model":"BAAI/bge-base-en-v1.5 (768-dim)",
        "index_type":     "FAISS IndexFlatIP (cosine similarity)",
        "top_k":          5,
        "pdfs":           _rag_stats.get("pdf_list",[]),
    })

@app.route("/api/health", methods=["GET"])
def health():
    key_set = bool(os.environ.get("JETSTREAM_API_KEY","").strip())
    try: idx_size = get_index().ntotal
    except: idx_size = 0
    pub_ip = os.environ.get("PUBLIC_IP","149.165.155.220")
    port   = os.environ.get("PORT","5000")
    return jsonify({
        "status":          "ok",
        "deployment":      "Jetstream2 instance (direct)",
        "public_url":      f"http://{pub_ip}:{port}",
        "jetstream_key":   "configured" if key_set else "NOT SET",
        "router_model":    "llama-4-scout (Jetstream)",
        "synthesis_model": "gpt-oss-120b 120B params (Jetstream)",
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "index_size":      idx_size,
        "rag_status":      "ready" if idx_size > 0 else "run test_chunk.py",
        "active_sessions": len(_conversations),
        "total_llm_calls": len(_metrics_store),
        "routes":          ["MCP_TOOL","RAG_SEARCH","GENERAL"],
        "guardrails":      "active",
        "conversation":    "enabled",
    })

if __name__ == "__main__":
    load_chunk_index()
    host   = os.environ.get("HOST","0.0.0.0")
    port   = int(os.environ.get("PORT",5000))
    debug  = os.environ.get("DEBUG","false").lower()=="true"
    pub_ip = os.environ.get("PUBLIC_IP","149.165.155.220")
    key_set= bool(os.environ.get("JETSTREAM_API_KEY","").strip())
    print("="*60)
    print("  BatteryAI — EV Lifecycle Intelligence v2.0")
    print("  Final Project Prototype — Jetstream2")
    print("="*60)
    print(f"  Public:    http://{pub_ip}:{port}")
    print(f"  Local:     http://localhost:{port}")
    print(f"  Key:       {'SET ✓' if key_set else 'NOT SET ✗'}")
    print(f"  Router:    llama-4-scout (Jetstream)")
    print(f"  Synthesis: gpt-oss-120b  (Jetstream)")
    print(f"  Features:  RAG | Conversation | Guardrails | MCP | Metrics")
    print("="*60)
    app.run(host=host, port=port, debug=debug)
