#!/bin/bash
# install.sh — Install BatteryAI dependencies on Jetstream2 Ubuntu instance
set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║   BatteryAI — Jetstream2 Instance Installer             ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# System check
python3 --version || { echo "[ERROR] Python3 not found"; exit 1; }
pip3 --version    || { echo "[ERROR] pip3 not found"; exit 1; }

echo "[1/4] Upgrading pip ..."
pip3 install --upgrade pip -q

echo "[2/4] Installing Python packages ..."
pip3 install flask flask-cors openai sentence-transformers faiss-cpu numpy pymupdf4llm pymupdf -q

echo "[3/4] Verifying ..."
python3 -c "import flask, openai, sentence_transformers, faiss; print('[OK] All packages verified')"

echo "[4/4] Creating directories ..."
mkdir -p chunks FinalProject templates

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Installation complete!                                  ║"
echo "║                                                          ║"
echo "║  Next steps:                                             ║"
echo "║    1. cp .env.template .env && nano .env                ║"
echo "║       → Set JETSTREAM_API_KEY and PUBLIC_IP             ║"
echo "║    2. cp *.pdf FinalProject/ && ./ingest.sh             ║"
echo "║    3. ./start.sh                                         ║"
echo "╚══════════════════════════════════════════════════════════╝"
