# scripts/mini_search_api.py
from fastapi import FastAPI, Query, Body
import pickle, math, re
from typing import List, Dict

app = FastAPI(title="Mini BM25 Search (+ /ask)")

# ---- Tokenizer (kept simple to match your existing index) ----
def tokenize(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+", s.lower())

# ---- Load BM25 index built by mini_bm25_index.py ----
def load_index(path="data/processed/bm25_index.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

IDX = load_index()

# ---- BM25 scoring (same as before) ----
def bm25_scores(query_tokens: List[str], k1=1.5, b=0.75) -> Dict[int, float]:
    N, avgdl = IDX["N"], IDX["avgdl"]
    df, tf, dl = IDX["df"], IDX["tf"], IDX["dl"]
    scores: Dict[int, float] = {}
    for term in set(query_tokens):
        n = df.get(term, 0)
        if n == 0:
            continue
        idf = math.log((N - n + 0.5) / (n + 0.5) + 1)
        for doc_id, counts in enumerate(tf):
            f = counts.get(term, 0)
            if f == 0:
                continue
            denom = f + k1 * (1 - b + b * dl[doc_id] / avgdl)
            s = idf * (f * (k1 + 1) / denom)
            scores[doc_id] = scores.get(doc_id, 0.0) + s
    return scores

# ---- Helpers for proximity + sentence picking ----
def min_token_distance(tokens: List[str], term_a: str, term_b: str):
    pos_a = [i for i, t in enumerate(tokens) if t == term_a]
    pos_b = [i for i, t in enumerate(tokens) if t == term_b]
    if not pos_a or not pos_b:
        return None
    return min(abs(a - b) for a in pos_a for b in pos_b)

def pick_sentences(text: str, keywords: List[str], max_sentences=2) -> List[str]:
    # Split into sentences and keep a couple that include any keyword
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    hits = []
    for s in parts:
        low = s.lower()
        if any(k in low for k in keywords):
            hits.append(s.strip())
        if len(hits) >= max_sentences:
            break
    if not hits and parts:
        hits = parts[:max_sentences]
    return hits

# ---- Endpoints ----
@app.get("/healthz")
def healthz():
    return {"ok": True, "docs": IDX["N"]}

@app.get("/search")
def search(q: str = Query(...), k: int = Query(5, ge=1, le=20)):
    qtoks = tokenize(q)
    scores = bm25_scores(qtoks)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    results = []
    for doc_id, score in ranked:
        results.append({
            "score": round(score, 4),
            "text": IDX["docs"][doc_id],
            "doc_path": IDX["meta"][doc_id]["doc_path"],
            "chunk_id": IDX["meta"][doc_id]["chunk_id"]
        })
    return {"query": q, "k": k, "results": results}

@app.post("/ask")
def ask(payload: dict = Body(...)):
    """
    Mock RAG:
    1) Retrieve top chunks (BM25)
    2) Add a tiny proximity bonus for domain pairs (e.g., 'excess' NEAR 'claim')
    3) Stitch 1–2 sentences into a short answer with [source: path] citations
    """
    q = (payload.get("q") or "").strip()
    if not q:
        return {"error": "missing q"}
    qtoks = tokenize(q)

    # 1) retrieve
    scores = bm25_scores(qtoks)
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]

    # 2) proximity bonus (stems kept simple to match tokenizer)
    KEY_PAIRS = [("excess", "claim"), ("wait", "period"), ("pre", "exist")]
    BONUS = 0.4
    WINDOW = 5
    reranked = []
    for doc_id, base in top:
        doc_tokens = tokenize(IDX["docs"][doc_id])
        bonus = 0.0
        for a, b in KEY_PAIRS:
            d = min_token_distance(doc_tokens, a, b)
            if d is not None and d <= WINDOW:
                bonus += BONUS
        # (Optional) prefer newer SPDS by filename hint
        path = IDX["meta"][doc_id]["doc_path"]
        if "spds" in path and ("2022" in path or "2023" in path or "2024" in path or "2025" in path):
            bonus += 0.2
        reranked.append((doc_id, base + bonus))
    ranked = sorted(reranked, key=lambda x: x[1], reverse=True)

    # 3) build answer from top 2
    keywords = [t for t in qtoks if len(t) > 2]
    picked_sents = []
    citations = []
    for doc_id, _ in ranked[:2]:
        text = IDX["docs"][doc_id]
        path = IDX["meta"][doc_id]["doc_path"]
        sents = pick_sentences(text, keywords, max_sentences=2)
        for s in sents:
            picked_sents.append(f"{s} [source: {path}]")
        citations.append(path)

    answer = " ".join(picked_sents) if picked_sents else "I couldn’t find a clear answer in the documents."
    return {"q": q, "answer": answer, "sources": list(dict.fromkeys(citations))}
