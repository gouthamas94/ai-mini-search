import os, pickle, json
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from ..analyzers.basic import analyze
from ..scoring.boosts import title_boost_score, proximity_bonus

ART = "tfidf.pkl"
DOCS = "docs.json"

def _load_chunks(chunks_path) -> List[Dict]:
    with open(chunks_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def build_index(chunks_path, index_dir,
                stopwords=True, stemming=False,
                title_boost=2.0, proximity_window=8):
    os.makedirs(index_dir, exist_ok=True)
    chunks = _load_chunks(chunks_path)

    # corpus for TF-IDF (use only content for vectorizer)
    contents = [c["content"] for c in chunks]

    def analyzer_fn(text):
        return analyze(text, use_stop=stopwords, use_stem=stemming)

    vectorizer = TfidfVectorizer(tokenizer=lambda x: x, preprocessor=lambda x: x, lowercase=False)
    X = vectorizer.fit_transform([analyzer_fn(t) for t in contents])

    meta = []
    # precompute analyzed titles & contents for boosts at query-time
    for c in chunks:
        meta.append({
            "id": c["id"],
            "title": c["title"],
            "doc_id": c["doc_id"],
            "page_start": c.get("page_start"),
            "page_end": c.get("page_end"),
            "content": c["content"],
            "title_terms": analyzer_fn(c["title"]),
            "content_terms": analyzer_fn(c["content"]),
        })

    with open(os.path.join(index_dir, ART), "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "X": X}, f)

    with open(os.path.join(index_dir, DOCS), "w", encoding="utf-8") as f:
        json.dump({"meta": meta,
                   "cfg": {"stopwords": stopwords, "stemming": stemming,
                           "title_boost": title_boost, "proximity_window": proximity_window}}, f)

def search(query, index_dir,
           stopwords=True, stemming=False,
           title_boost=2.0, proximity_window=8, k=10):
    import numpy as np
    with open(os.path.join(index_dir, ART), "rb") as f:
        art = pickle.load(f)
    with open(os.path.join(index_dir, DOCS), "r", encoding="utf-8") as f:
        store = json.load(f)
    vectorizer = art["vectorizer"]
    X = art["X"]
    meta = store["meta"]

    # analyze query
    q_terms = analyze(query, use_stop=stopwords, use_stem=stemming)
    if not q_terms:
        return []

    # base tf-idf score
    q_vec = vectorizer.transform([q_terms])
    base = (X @ q_vec.T).toarray().ravel()  # cosine-ish since vectors are L2-normalized by default

    # boosts
    add = np.zeros_like(base, dtype=float)
    for i, m in enumerate(meta):
        add[i] += title_boost_score(q_terms, m["title_terms"], boost=title_boost)
        add[i] += proximity_bonus(q_terms, m["content_terms"], window=proximity_window, max_bonus=1.0)

    scores = base + add
    idx = np.argsort(-scores)[:k]
    results = []
    for i in idx:
        m = meta[i]
        results.append({
            "id": m["id"],
            "title": m["title"],
            "doc_id": m["doc_id"],
            "page_start": m["page_start"],
            "page_end": m["page_end"],
            "score": float(scores[i]),
            "snippet": _make_snippet(m["content"], q_terms)
        })
    return results

def _make_snippet(text, q_terms, width=160):
    # simple highlight around first match
    low = text.lower()
    pos = min((low.find(t) for t in q_terms if low.find(t) != -1), default=0)
    start = max(0, pos - width//4)
    end = min(len(text), start + width)
    return text[start:end].replace("\n"," ")
