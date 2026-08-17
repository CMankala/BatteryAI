#!/bin/bash
# ingest.sh — Ingest PDFs into FAISS vector knowledge base
set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║   BatteryAI — PDF Ingestion Pipeline                    ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

DATA_DIR="${1:-FinalProject}"
PDF_COUNT=$(find "$DATA_DIR" -name "*.pdf" 2>/dev/null | wc -l)
echo "[INFO] Source: $DATA_DIR  |  PDFs found: $PDF_COUNT"

if [ "$PDF_COUNT" -eq 0 ]; then
    echo "[ERROR] No PDFs in $DATA_DIR/"
    echo "        Copy your PDF files there and re-run."
    exit 1
fi

echo "[INFO] Starting ingestion (downloads BGE model ~400MB first time) ..."
python3 test_chunk.py

echo ""
echo "[DONE] Ingestion complete. FAISS index ready."
echo "       Run ./start.sh to launch the server."
