Build a tiny search service on your laptop that returns the right paragraph with a citation.
No AI model, no databases, no heavy deps — just Python, FastAPI, and BM25.

# What you get

/search API endpoint (FastAPI) that returns top-k snippets from your .txt files with file paths as citations.

Simple BM25 keyword ranking (no external libraries).

Optional evaluation script (precision@5, MRR).

# Prerequisites

macOS (works elsewhere too)

Python 3.11 (recommended)

pip, venv

# 0) Create project folder & venv

mkdir -p mini_search && cd mini_search
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel
pip install fastapi==0.115.0 uvicorn==0.30.6

# 1) Add tiny docs

mkdir -p data/raw
cat > data/raw/policy_faq.txt <<'TXT'
Home insurance covers loss or damage to your home and contents.
Excess is the amount you pay when you make a claim.
TXT

cat > data/raw/auto_terms.txt <<'TXT'
Comprehensive car insurance covers your car and others' property.
Excess may apply.
TXT

# 2) Create scripts (copy from sections below)

# scripts/mini_ingest.py

# scripts/mini_bm25_index.py

# scripts/mini_search_api.py

# (optional) scripts/eval_bm25_mini.py

# 3) Ingest -> chunks

python scripts/mini_ingest.py --src data/raw --out data/processed/chunks.jsonl

# 4) Build BM25 index

python scripts/mini_bm25_index.py --chunks data/processed/chunks.jsonl --out data/processed/bm25_index.pkl

# 5) Run API

uvicorn scripts.mini_search_api:app --reload

# Open:

# http://127.0.0.1:8000/healthz

# http://127.0.0.1:8000/search?q=what+is+excess&k=5

# 6) (Optional) Evaluate

mkdir -p data/eval
cat > data/eval/qa.jsonl <<'JSONL'
{"q":"what is excess","gold_path":"data/raw/policy_faq.txt"}
{"q":"comprehensive insurance","gold_path":"data/raw/auto_terms.txt"}
JSONL
python scripts/eval_bm25_mini.py --index data/processed/bm25_index.pkl --qa data/eval/qa.jsonl --k 5
