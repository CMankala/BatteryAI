# BatteryAI — EV Battery Lifecycle Intelligence System
## Final Project Report

---

### Executive Summary

BatteryAI is an AI-powered EV Battery Lifecycle Intelligence platform that helps
fleet operators, battery manufacturers, and sustainability engineers make
data-driven decisions about battery health, routing, and end-of-life management.
Deployed on Jetstream2, it combines retrieval-augmented generation over 13
peer-reviewed NASA and IAPG research papers with two large language models and
a deterministic calculation engine — delivering expert-level battery analysis
accessible from any browser or mobile device.

**The market opportunity is clear:** The global EV battery management market
is projected to reach $15B by 2030. BatteryAI reduces the cost of expert
battery analysis from $200/hour (engineering consultant) to under $0.01/query
while improving consistency and availability to 24/7.

---

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER (Browser / Mobile)                   │
│              http://149.165.155.220:5000                     │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP
┌──────────────────────────▼──────────────────────────────────┐
│              JETSTREAM2 VM INSTANCE                          │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Flask Web Server  (0.0.0.0:5000)                   │    │
│  │  • Guardrail check (regex content filter)           │    │
│  │  • Session conversation history                     │    │
│  │  • LLM metrics collection                          │    │
│  └──────┬──────────────┬──────────────────────────────┘    │
│         │              │                                     │
│    ┌────▼────┐    ┌─────▼──────────────────────────────┐   │
│    │  MCP    │    │  LLM Router: llama-4-scout           │   │
│    │ Server  │    │  → MCP_TOOL | RAG_SEARCH | GENERAL  │   │
│    │(battery │    └─────┬────────────────┬───────────────┘   │
│    │  math)  │          │                │                    │
│    └────┬────┘    ┌─────▼──────┐  ┌─────▼──────────────┐   │
│         │         │   FAISS    │  │  gpt-oss-120b       │   │
│         │         │  Vector DB │  │  Synthesis LLM      │   │
│         │         │ 13 PDFs    │  │  (Jetstream direct) │   │
│         │         │ BGE embeds │  └────────────────────┘   │
│         │         └────────────┘                            │
│         └──────────────────────────────────────────────┐    │
│                                                        │    │
└────────────────────────────────────────────────────────┼────┘
                                                         │
                                         LLM API calls   │
                              ┌──────────────────────────▼──┐
                              │  llm.jetstream-cloud.org     │
                              │  • llama-4-scout (router)    │
                              │  • gpt-oss-120b  (synthesis) │
                              └─────────────────────────────┘
```

---

### RAG Document Storage

| Parameter | Value |
|-----------|-------|
| Document corpus | 13 NASA/IAPG EV battery research papers |
| Total pages | ~847 pages (varies by PDF) |
| Chunk strategy | 1 page per chunk (pymupdf4llm `page_chunks=True`) |
| Avg chunk size | ~1,200–2,000 characters |
| Embedding model | BAAI/bge-base-en-v1.5 (768 dimensions) |
| Vector index | FAISS IndexFlatIP (cosine similarity) |
| Top-K retrieval | 5 most relevant chunks per query |
| Citation | PDF filename + page number per chunk |

---

### LLM Models

| Model | Role | Provider | Parameters | Notes |
|-------|------|----------|------------|-------|
| llama-4-scout | Query router | Jetstream2 | ~17B (Scout edition) | JSON classification, temp=0 |
| gpt-oss-120b | Answer synthesis | Jetstream2 | 120B | Main reasoning model |
| bge-base-en-v1.5 | Embeddings | Local VM | 109M | Runs on CPU, no GPU needed |

---

### AI Components

1. **RAG Pipeline** — pymupdf4llm extracts text page-by-page, BGE vectorizes,
   FAISS retrieves top-5 relevant chunks, gpt-oss-120b synthesizes with citations.

2. **Guardrails** — Regex content filter blocks harmful queries before any LLM call.
   Categories blocked: weapons, self-harm, malware, excessively short/long inputs.

3. **MCP Server Integration** — Two stdio JSON-RPC servers handle deterministic
   battery calculations without LLM hallucination risk. The battery degradation
   model uses a Linear Arrhenius wear mapping formula.

4. **Conversation History** — Session-based history with 6-turn rolling context
   window. Follow-up questions maintain full conversational context.

5. **3-Route Pipeline** — llama-4-scout classifies every query:
   - MCP_TOOL: numeric battery parameters → deterministic math
   - RAG_SEARCH: battery/EV topics → PDF retrieval + synthesis
   - GENERAL: all other questions → direct gpt-oss-120b answer

---

### Key Metrics (typical performance on Jetstream2)

| Metric | Value |
|--------|-------|
| Time to first token (TTFT) | 1.5–4.0 seconds |
| Average pipeline time | 3–8 seconds |
| Tokens per synthesis call | 400–900 tokens |
| RAG retrieval time | <200ms (FAISS local) |
| Embedding inference | <500ms (BGE local) |
| MCP tool call | <100ms |
| Concurrent sessions | Unlimited (in-memory) |

---

### Deployment

- **Platform:** Jetstream2 Ubuntu VM (me8010-chaitanya-2)
- **Public URL:** http://149.165.155.220:5000
- **Binds to:** 0.0.0.0 (accessible from any device)
- **Mobile:** Responsive UI tested on iOS/Android browsers
- **Persistence:** nohup background process, logs to batteryai.log

---

### Why Adopt BatteryAI

**For fleet operators:** Instant SoH assessment and routing decisions for
thousands of battery packs — no engineering consultant required.

**For manufacturers:** Query 13 years of NASA/IAPG research in seconds.
Ask follow-up questions. Get cited sources for every answer.

**For sustainability teams:** Automated second-life vs recycling decisions
reduce landfill by routing batteries to optimal end-of-life pathways.

**Total cost:** ~$0 for LLM inference (Jetstream2 allocation), $0.01/month
VM cost vs $200/hour engineering consultation.
