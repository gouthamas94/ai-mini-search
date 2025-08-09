# scripts/mini_bm25_index.py
from pathlib import Path
import json, math, pickle, re, argparse
from collections import defaultdict

def tokenize(s): return re.findall(r"[A-Za-z0-9]+", s.lower())

def build_index(chunks_path):
    docs = []
    meta = []
    for i, line in enumerate(Path(chunks_path).read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        docs.append(row["text"])
        meta.append({"doc_path": row["doc_path"], "chunk_id": row["chunk_id"]})
    print(docs)
    print(meta)
    N = len(docs)
    toks = [tokenize(d) for d in docs]
    print(toks)
    dl = [len(t) for t in toks]
    avgdl = sum(dl)/N if N else 0.0

    df = defaultdict(int)
    tf = []
    for d in toks:
        counts = defaultdict(int)
        for t in d: counts[t] += 1
        tf.append(counts)
        for t in set(d): df[t] += 1

    return {"docs": docs, "meta": meta, "tf": tf, "df": dict(df), "dl": dl, "avgdl": avgdl, "N": N}

def save(obj, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f: pickle.dump(obj, f)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--out", default="data/processed/bm25_index.pkl")
    a = ap.parse_args()
    idx = build_index(a.chunks)
    save(idx, a.out)
    print(f"wrote {a.out}, docs={idx['N']}, avgdl={idx['avgdl']:.1f}")