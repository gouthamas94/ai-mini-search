# scripts/eval_bm25_mini.py
from pathlib import Path
import json, math, pickle, re, argparse

def tokenize(s): return re.findall(r"[A-Za-z0-9]+", s.lower())

def load_index(path):
    with open(path, "rb") as f: return pickle.load(f)

def bm25_scores(IDX, query_tokens, k1=1.5, b=0.75):
    N, avgdl = IDX["N"], IDX["avgdl"]
    df, tf, dl = IDX["df"], IDX["tf"], IDX["dl"]
    scores = {}
    for term in set(query_tokens):
        n = df.get(term, 0)
        if n == 0: continue
        idf = math.log((N - n + 0.5)/(n + 0.5) + 1)
        for doc_id, counts in enumerate(tf):
            f = counts.get(term, 0)
            if f == 0: continue
            denom = f + k1*(1 - b + b*dl[doc_id]/avgdl)
            s = idf * (f * (k1 + 1) / denom)
            scores[doc_id] = scores.get(doc_id, 0.0) + s
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/processed/bm25_index.pkl")
    ap.add_argument("--qa", default="data/eval/qa.jsonl")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    IDX = load_index(a.index)
    qa_lines = Path(a.qa).read_text(encoding="utf-8").splitlines()
    golds = [json.loads(x) for x in qa_lines if x.strip()]

    hits = 0; rr_sum = 0.0
    for row in golds:
        q, gold = row["q"], row["gold_path"]
        ranked = bm25_scores(IDX, tokenize(q))
        topk = [doc_id for doc_id, _ in ranked[:a.k]]
        topk_paths = [IDX["meta"][i]["doc_path"] for i in topk]
        present = gold in topk_paths
        if present:
            hits += 1
            rank = topk_paths.index(gold) + 1
            rr_sum += 1.0/rank
        print(f"Q: {q}\n  gold={gold}\n  topk={topk_paths}\n  hit={present}\n")

    n = len(golds)
    prec_at_k = hits/n if n else 0.0
    mrr = rr_sum/n if n else 0.0
    print(f"precision@{a.k}={prec_at_k:.3f}   MRR={mrr:.3f}")
