"""
api_server.py — Flask SSE Bridge (v2 with metrics endpoints)
=============================================================
New endpoints:
  GET  /metrics          — returns all CallMetrics recorded this session
  GET  /metrics/summary  — aggregate session totals
  POST /batch            — run all 30 prompts, stream progress events
  POST /batch/reset      — clear the metrics session
"""

import json
import time
import threading
from flask import Flask, request, Response, jsonify
from flask_cors import CORS

from orchestrator import execute_pipeline, mcp_pool, MCP_REGISTRY
from energy_profiler import get_session, reset_session
from batch_runner import BATCH_PROMPTS, run_batch, aggregate_prompt_metrics, export_results

app = Flask(__name__)
CORS(app)


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "mcp_servers": [{"id": c["id"], "description": c["description"]} for c in MCP_REGISTRY],
        "prompt_count": len(BATCH_PROMPTS),
    })


# ---------------------------------------------------------------------------
# Single query with SSE pipeline events + metrics event
# ---------------------------------------------------------------------------

@app.route("/query", methods=["POST"])
def query():
    body = request.get_json(force=True)
    user_query = (body or {}).get("query", "").strip()
    prompt_index = int((body or {}).get("prompt_index", 0))
    if not user_query:
        return jsonify({"error": "Empty query"}), 400

    def generate():
        q = []
        lock = threading.Lock()
        done = threading.Event()

        def cb(stage, message):
            with lock:
                q.append({"stage": stage, "message": message, "ts": int(time.time() * 1000)})

        def run():
            try:
                answer, metrics = execute_pipeline(user_query, prompt_index=prompt_index, event_cb=cb)
                cb("answer", answer)
            except Exception as e:
                cb("error", str(e))
            finally:
                done.set()

        threading.Thread(target=run, daemon=True).start()

        while not done.is_set() or q:
            with lock:
                batch = q[:]
                q.clear()
            for ev in batch:
                yield _sse(ev)
            if not batch:
                time.sleep(0.05)

        with lock:
            for ev in q:
                yield _sse(ev)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Metrics endpoints
# ---------------------------------------------------------------------------

@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify(get_session().to_records())


@app.route("/metrics/summary", methods=["GET"])
def metrics_summary():
    return jsonify(get_session().summary())


@app.route("/batch/reset", methods=["POST"])
def batch_reset():
    reset_session()
    return jsonify({"status": "session reset"})


# ---------------------------------------------------------------------------
# Batch endpoint — streams progress as SSE, returns rows at end
# ---------------------------------------------------------------------------

@app.route("/batch", methods=["POST"])
def batch():
    body = request.get_json(force=True) or {}
    start      = int(body.get("start", 0))
    end        = int(body.get("end", 30))
    workers    = int(body.get("workers", 1))
    delay      = float(body.get("delay", 0.3))
    export     = bool(body.get("export", False))

    def generate():
        rows = []
        lock = threading.Lock()
        done = threading.Event()

        def run():
            for i in range(start, min(end, len(BATCH_PROMPTS))):
                prompt = BATCH_PROMPTS[i]
                yield_q = []
                try:
                    answer, call_metrics = execute_pipeline(
                        prompt, prompt_index=i,
                        event_cb=lambda s, m: None,  # suppress per-step events in batch
                    )
                except Exception as e:
                    answer = f"[ERROR] {e}"
                    call_metrics = []

                row = aggregate_prompt_metrics(i, prompt, call_metrics)
                row["answer_preview"] = answer[:200]
                with lock:
                    rows.append(row)
                    # stream progress
                    yield_q.append({"stage": "batch_progress", "index": i + 1, "total": end - start, "row": row})

                for item in yield_q:
                    pass  # can't yield from thread; use queue instead

                if i < end - 1 and delay > 0:
                    time.sleep(delay)

            done.set()

        q = []
        ql = threading.Lock()
        done2 = threading.Event()

        def run2():
            for i in range(start, min(end, len(BATCH_PROMPTS))):
                prompt = BATCH_PROMPTS[i]
                try:
                    answer, call_metrics = execute_pipeline(prompt, prompt_index=i, event_cb=lambda s, m: None)
                except Exception as e:
                    answer, call_metrics = f"[ERROR] {e}", []
                row = aggregate_prompt_metrics(i, prompt, call_metrics)
                row["answer_preview"] = answer[:200]
                with ql:
                    q.append(row)
                    rows.append(row)
                if i < end - 1 and delay > 0:
                    time.sleep(delay)
            done2.set()

        threading.Thread(target=run2, daemon=True).start()

        sent = 0
        while not done2.is_set() or sent < len(rows):
            with ql:
                new_rows = rows[sent:]
            for row in new_rows:
                yield _sse({"stage": "batch_row", "data": row, "ts": int(time.time() * 1000)})
                sent += 1
            if not new_rows:
                time.sleep(0.2)

        summary = get_session().summary()
        yield _sse({"stage": "batch_complete", "summary": summary, "ts": int(time.time() * 1000)})

        if export:
            export_results(rows)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Prompts list
# ---------------------------------------------------------------------------

@app.route("/prompts", methods=["GET"])
def prompts():
    return jsonify([{"index": i + 1, "text": p} for i, p in enumerate(BATCH_PROMPTS)])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp_pool.start_all()
    try:
        print("[API SERVER] Starting on http://localhost:5050")
        app.run(host="0.0.0.0", port=5050, threaded=True, debug=False)
    finally:
        mcp_pool.shutdown()
