# BatteryAI v2.0 — Cline Setup Prompt
## Final Project Prototype — Jetstream2 Direct Deployment

---

## HOW TO USE
1. Install VS Code → code.visualstudio.com
2. Install "Remote - SSH" extension in VS Code
3. Connect: Ctrl+Shift+P → "Remote-SSH: Connect to Host" → exouser@149.165.155.220
4. Install Cline extension inside the remote VS Code session
5. Open folder: /home/exouser/batteryai
6. Open Cline: Ctrl+Shift+P → "Cline: Open In New Tab"
7. Paste everything inside the triple-backtick block below into Cline

---

```
You are a senior Python/Flask developer deploying the BatteryAI Final Project
Prototype on a Jetstream2 VM instance at 149.165.155.220.

You are connected via VS Code Remote-SSH. The terminal runs ON the Jetstream VM.
All commands execute directly on the VM — no SSH tunnel needed for Jetstream LLMs.

## PROJECT OVERVIEW
BatteryAI is an EV Battery Lifecycle Intelligence System with:
  - RAG over 13 NASA/IAPG PDF papers (pymupdf4llm + FAISS + BGE embeddings)
  - Full conversation history per browser session
  - 3-route pipeline: MCP_TOOL | RAG_SEARCH | GENERAL
  - Guardrails: content safety filter on all queries
  - MCP Server: battery math + thermal calculations (stdio JSON-RPC)
  - LLM Metrics: TTFT, tokens, latency per call
  - Mobile-responsive UI, public IP access

## LLM STACK (Jetstream-direct, no tunnel needed)
  Router:    llama-4-scout  → llm.jetstream-cloud.org/llama-4-scout/v1
  Synthesis: gpt-oss-120b   → llm.jetstream-cloud.org/gpt-oss-120b/v1
  Embeddings: BAAI/bge-base-en-v1.5 (runs locally on the VM)

## FILES IN /home/exouser/batteryai/
  app.py              ← main Flask app (updated v2.0)
  test_chunk.py       ← PDF ingestion with page tracking
  index.html          ← mobile-responsive UI
  mcp_server.py       ← battery math MCP
  mcp_thermal_server.py ← thermal MCP
  requirements.txt
  .env.template
  FinalProject/       ← 13 PDF files (should already be here)

---

## STEP 1 — Verify you are on the VM
Run: hostname && whoami && python3 --version
Expected: me8010-chaitanya-2, exouser, Python 3.10+

## STEP 2 — Set up project directory
Run:
  mkdir -p ~/batteryai/FinalProject ~/batteryai/templates ~/batteryai/chunks
  cd ~/batteryai
  ls

Report what files are present.

## STEP 3 — Install/update all dependencies
Run:
  pip install --upgrade pip -q
  pip install flask flask-cors openai sentence-transformers faiss-cpu numpy pymupdf4llm pymupdf -q
  python3 -c "import flask,openai,sentence_transformers,faiss,pymupdf4llm,fitz; print('ALL OK')"

If fitz import fails: pip install pymupdf

## STEP 4 — Create/update .env
Run:
  cat > ~/batteryai/.env << 'EOF'
  JETSTREAM_API_KEY=PASTE_YOUR_KEY_HERE
  PUBLIC_IP=149.165.155.220
  FLASK_SECRET=batteryai-secret-2024
  HOST=0.0.0.0
  PORT=5000
  DEBUG=false
  EOF

Then verify: cat ~/batteryai/.env (show me first 8 chars of key only)

## STEP 5 — Test Jetstream LLM connectivity
Run:
  python3 - << 'PYEOF'
  import os
  for line in open('/home/exouser/batteryai/.env'):
      k,_,v = line.strip().partition('=')
      if k and not k.startswith('#'): os.environ.setdefault(k.strip(),v.strip())
  from openai import OpenAI
  key = os.environ.get('JETSTREAM_API_KEY','')
  print(f'Key prefix: {key[:8]}...')
  c = OpenAI(base_url='https://llm.jetstream-cloud.org/gpt-oss-120b/v1', api_key=key)
  r = c.chat.completions.create(model='gpt-oss-120b',
      messages=[{'role':'user','content':'Reply: GPT_OSS_OK'}], max_tokens=10)
  print('Synthesis:', r.choices[0].message.content)
  c2 = OpenAI(base_url='https://llm.jetstream-cloud.org/llama-4-scout/v1', api_key=key)
  r2 = c2.chat.completions.create(model='llama-4-scout',
      messages=[{'role':'user','content':'Reply: LLAMA_OK'}], max_tokens=10)
  print('Router:', r2.choices[0].message.content)
  PYEOF

Expected:
  Synthesis: GPT_OSS_OK
  Router:    LLAMA_OK

## STEP 6 — Copy index.html to templates/
Run:
  mkdir -p ~/batteryai/templates
  cp ~/batteryai/index.html ~/batteryai/templates/index.html
  ls ~/batteryai/templates/

## STEP 7 — Verify PDFs are in FinalProject/
Run:
  ls ~/batteryai/FinalProject/*.pdf | wc -l
  ls ~/batteryai/FinalProject/

Should show 13 PDF files. If missing, run:
  # From PowerShell on laptop:
  # scp C:\Users\chait\Desktop\jsbatteryai\FinalProject\*.pdf exouser@149.165.155.220:~/batteryai/FinalProject/

## STEP 8 — Run PDF ingestion (builds FAISS index with page tracking)
Run:
  cd ~/batteryai
  python3 test_chunk.py

This will:
  - Extract text from each PDF page using pymupdf4llm
  - Track page numbers per chunk in chunk_index.json
  - Vectorize with BAAI/bge-base-en-v1.5 (downloads ~400MB first time)
  - Save FAISS index to ev_batt_index.faiss
  - Save stats to rag_stats.json

Expected final output:
  INGESTION COMPLETE
  PDFs:    13
  Pages:   <total>
  Chunks:  <total>

## STEP 9 — Open port 5000
Run:
  sudo iptables -I INPUT -p tcp --dport 5000 -j ACCEPT 2>/dev/null || true
  echo "Port 5000 open"

Also verify in Exosphere Security Groups that TCP port 5000 is allowed.

## STEP 10 — Start the Flask server
Run:
  cd ~/batteryai
  pkill -f app.py 2>/dev/null || true
  sleep 1
  set -a && source .env && set +a
  python3 app.py

Expected startup output:
  ============================================================
    BatteryAI — EV Lifecycle Intelligence v2.0
    Final Project Prototype — Jetstream2
  ============================================================
    Public:    http://149.165.155.220:5000
    Local:     http://localhost:5000
    Key:       SET ✓
    Router:    llama-4-scout (Jetstream)
    Synthesis: gpt-oss-120b  (Jetstream)
    Features:  RAG | Conversation | Guardrails | MCP | Metrics
  ============================================================

## STEP 11 — Test all endpoints (second terminal)
Open a NEW terminal tab. Run:

  # Health check
  curl -s http://127.0.0.1:5000/api/health | python3 -m json.tool

  # RAG stats (shows pages/chunks/PDFs)
  curl -s http://127.0.0.1:5000/api/rag-stats | python3 -m json.tool

  # General question
  curl -s -X POST http://127.0.0.1:5000/api/query \
    -H "Content-Type: application/json" \
    -d '{"query":"What is the capital of Italy?","session_id":"test1"}' \
    | python3 -m json.tool

  # Battery RAG question (should cite PDF sources)
  curl -s -X POST http://127.0.0.1:5000/api/query \
    -H "Content-Type: application/json" \
    -d '{"query":"What causes capacity fade in lithium ion batteries?","session_id":"test1"}' \
    | python3 -m json.tool

  # Follow-up conversation test
  curl -s -X POST http://127.0.0.1:5000/api/query \
    -H "Content-Type: application/json" \
    -d '{"query":"Can you explain more about that?","session_id":"test1"}' \
    | python3 -m json.tool

  # Battery SoH calculation
  curl -s -X POST http://127.0.0.1:5000/api/query \
    -H "Content-Type: application/json" \
    -d '{"query":"Battery: 80 Ah, 950 cycles, 28 milliohm. What is the SoH?","session_id":"test2"}' \
    | python3 -m json.tool

  # Metrics
  curl -s http://127.0.0.1:5000/api/metrics | python3 -m json.tool

## STEP 12 — Open in browser
Visit: http://149.165.155.220:5000

Test all 6 tabs:
  💬 Chat      → ask battery + general questions, verify conversation memory
  🔋 Calculator → enter 80Ah / 28mΩ / 950 cycles → Calculate SoH
  📚 Documents  → verify PDF list, page count, chunk count shown
  📊 Metrics    → verify TTFT and token counts after queries
  🗄️ Inventory  → look up BMS-CELL-2022
  ℹ️ About      → verify system health status

## STEP 13 — Run as background service (keep running after terminal close)
Run:
  cd ~/batteryai
  pkill -f app.py 2>/dev/null || true
  set -a && source .env && set +a
  nohup python3 app.py > batteryai.log 2>&1 &
  echo "PID: $!"
  sleep 2
  curl -s http://127.0.0.1:5000/api/health | python3 -m json.tool

To view logs: tail -f ~/batteryai/batteryai.log
To stop:      pkill -f app.py

---

## TROUBLESHOOTING

"Access restricted to Jetstream2 networks":
  → You must run this on the Jetstream VM, not your laptop.
  → Confirm: curl -s ifconfig.me should show a Jetstream IP.

"TemplateNotFound: index.html":
  → cp ~/batteryai/index.html ~/batteryai/templates/index.html

"ModuleNotFoundError: fitz":
  → pip install pymupdf

"index_size: 0" in health:
  → python3 ~/batteryai/test_chunk.py

Port 5000 connection refused from browser:
  → sudo iptables -I INPUT -p tcp --dport 5000 -j ACCEPT
  → Also add port 5000 in Exosphere Security Groups

"401 Unauthorized" from Jetstream:
  → JETSTREAM_API_KEY is wrong — verify at jetstream-cloud.org

---

## FINAL CONFIRMATION CHECKLIST
Report all of these:
  [ ] curl http://127.0.0.1:5000/api/health → status:ok, index_size > 0
  [ ] curl http://127.0.0.1:5000/api/rag-stats → total_pdfs:13, total_pages > 0
  [ ] General query → route:GENERAL, provider:jetstream-gpt-oss-120b
  [ ] RAG query → route:RAG_SEARCH, sources list non-empty
  [ ] Battery query → route:MCP_TOOL, calculated_soh_pct shown
  [ ] Follow-up → conversation_turn > 1 (history working)
  [ ] Metrics → ttft_s shown, total_tokens > 0
  [ ] Browser: http://149.165.155.220:5000 loads UI
  [ ] Mobile: open on phone, UI renders correctly
```

---

## VS Code + Cline Connection Steps (from your laptop)

```
1. Open VS Code on your laptop
2. Install "Remote - SSH" extension
3. Ctrl+Shift+P → "Remote-SSH: Connect to Host"
4. Type: exouser@149.165.155.220
5. Select Linux, accept fingerprint
6. Once connected (green bar shows SSH: 149.165.155.220):
   - Click Extensions → search "Cline" → Install in SSH
   - File → Open Folder → /home/exouser/batteryai
   - Ctrl+Shift+P → "Cline: Open In New Tab"
   - Configure Cline with your OpenAI key (Cline needs it for its own planning)
   - Paste the prompt above
```
