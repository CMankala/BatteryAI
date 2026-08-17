#!/bin/bash
# start.sh — Launch BatteryAI on Jetstream2 instance
# Binds to 0.0.0.0 so the app is reachable via public IP
set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║   BatteryAI — EV Battery Lifecycle AI                    ║"
echo "║   Jetstream2 Instance — Direct LLM Access                ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Load .env
if [ -f ".env" ]; then
    set -a
    source .env
    set +a
    echo "[OK] .env loaded"
else
    echo "[ERROR] .env not found. Run: cp .env.template .env && nano .env"
    exit 1
fi

# Validate Jetstream key
if [ -z "$JETSTREAM_API_KEY" ] || [ "$JETSTREAM_API_KEY" = "your-jetstream-api-key-here" ]; then
    echo "[ERROR] JETSTREAM_API_KEY not set or still placeholder."
    echo "        Edit .env and set your real Jetstream API key."
    exit 1
fi

PORT="${PORT:-5000}"
PUBLIC_IP="${PUBLIC_IP:-$(curl -s --max-time 5 ifconfig.me 2>/dev/null || hostname -I | awk '{print $1}')}"
export PUBLIC_IP

echo ""
echo "  [✓] Jetstream key:   SET"
echo "  [✓] Router:          llama-4-scout   (llm.jetstream-cloud.org)"
echo "  [✓] Synthesis:       gpt-oss-120b    (llm.jetstream-cloud.org)"
echo "  [✓] Port:            $PORT"
echo ""

# Create templates/ if needed
mkdir -p templates
if [ ! -f "templates/index.html" ]; then
    cp index.html templates/index.html
    echo "  [OK] Copied index.html → templates/"
fi

# Check FAISS index
if [ -f "ev_batt_index.faiss" ]; then
    echo "  [✓] FAISS index found — RAG enabled"
else
    echo "  [!] No FAISS index — run ./ingest.sh to enable RAG"
fi

echo ""
echo "  ┌────────────────────────────────────────────────────┐"
echo "  │  Local:    http://localhost:$PORT                    │"
echo "  │  Public:   http://$PUBLIC_IP:$PORT                  │"
echo "  │                                                      │"
echo "  │  Share the Public URL with your team/browser        │"
echo "  │  Press Ctrl+C to stop                               │"
echo "  └────────────────────────────────────────────────────┘"
echo ""

export FLASK_APP=app.py
python3 app.py
