#!/usr/bin/env python3
"""
test_chunk.py — PDF Ingestion Pipeline
Extracts text from PDFs using pymupdf4llm, chunks by page,
vectorizes with BAAI/bge-base-en-v1.5, saves FAISS index.
Tracks: total pages, chunk size, source PDF per chunk.
"""
import os, json, time
import numpy as np
import faiss
import pymupdf4llm
import fitz  # PyMuPDF for page count
from sentence_transformers import SentenceTransformer

CHUNK_DIR  = "chunks"
INDEX_FILE = "ev_batt_index.faiss"
INDEX_MAP  = "chunk_index.json"   # chunk_id -> {pdf, page}
STATS_FILE = "rag_stats.json"     # summary stats for /api/rag-stats
DATA_DIR   = "FinalProject"

def build_knowledge_base():
    os.makedirs(DATA_DIR,  exist_ok=True)
    os.makedirs(CHUNK_DIR, exist_ok=True)

    pdfs = sorted([f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")])
    if not pdfs:
        print(f"[ERROR] No PDFs in {DATA_DIR}/"); return

    print(f"[INFO] Found {len(pdfs)} PDFs")
    print("[INFO] Loading BAAI/bge-base-en-v1.5 (~400MB first download)...")
    t0       = time.perf_counter()
    embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
    print(f"[INFO] Embedder loaded in {time.perf_counter()-t0:.1f}s")

    index      = faiss.IndexFlatIP(embedder.get_sentence_embedding_dimension())
    chunk_map  = {}   # str(chunk_id) -> {pdf, page}
    global_idx = 0
    total_pages = 0
    pdf_list    = []

    for pdf in pdfs:
        pdf_path = os.path.join(DATA_DIR, pdf)
        print(f"\n[PROCESS] {pdf}")

        # Count pages
        try:
            doc        = fitz.open(pdf_path)
            page_count = len(doc)
            doc.close()
            total_pages += page_count
            print(f"          Pages: {page_count}")
        except Exception as e:
            print(f"          Page count error: {e}")
            page_count = 0

        # Extract text chunks (one chunk per page)
        try:
            pages  = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
            chunks = [(i+1, p["text"]) for i,p in enumerate(pages)
                      if p.get("text","").strip()]
        except Exception as e:
            print(f"[SKIP] {pdf}: {e}"); continue

        if not chunks:
            print(f"[SKIP] {pdf} — no text"); continue

        texts   = [c[1] for c in chunks]
        pages_n = [c[0] for c in chunks]

        # Char stats for reporting
        avg_chars = sum(len(t) for t in texts)//len(texts)
        print(f"          Chunks: {len(texts)} | Avg chars/chunk: {avg_chars}")

        # Vectorize
        vectors = embedder.encode(
            texts, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)
        index.add(vectors.astype(np.float32))

        for text, page_num in zip(texts, pages_n):
            chunk_path = os.path.join(CHUNK_DIR, f"chunk_{global_idx:06d}.txt")
            with open(chunk_path, "w", encoding="utf-8") as f:
                f.write(text)
            chunk_map[str(global_idx)] = {"pdf": pdf, "page": page_num}
            global_idx += 1

        pdf_list.append({"name":pdf,"pages":page_count,"chunks":len(texts)})

    # Save FAISS index
    faiss.write_index(index, INDEX_FILE)

    # Save chunk->PDF map (with page numbers)
    with open(INDEX_MAP, "w", encoding="utf-8") as f:
        json.dump(chunk_map, f, indent=2)

    # Save summary stats
    stats = {
        "total_pdfs":   len(pdfs),
        "total_pages":  total_pages,
        "total_chunks": global_idx,
        "chunk_size":   "1 page per chunk (pymupdf4llm page_chunks=True)",
        "embedding_model": "BAAI/bge-base-en-v1.5 (768 dimensions)",
        "index_type":   "FAISS IndexFlatIP",
        "pdf_list":     pdf_list,
        "ingested_at":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  INGESTION COMPLETE")
    print(f"  PDFs:       {len(pdfs)}")
    print(f"  Pages:      {total_pages}")
    print(f"  Chunks:     {global_idx}")
    print(f"  Chunk size: 1 page per chunk")
    print(f"  Embedding:  BAAI/bge-base-en-v1.5 (768-dim)")
    print(f"  Index:      {INDEX_FILE}")
    print(f"  Map:        {INDEX_MAP}")
    print(f"{'='*50}")

if __name__ == "__main__":
    build_knowledge_base()
