# scripts/mini_ingest.py
from pathlib import Path
import json, argparse, re

def chunk_text(text, max_chars=1000, overlap=100):
    i = 0
    n = len(text)
    step = max_chars - overlap
    while i < n:
        yield text[i:i+max_chars]
        i += step

def tokenize(s):
    return re.findall(r"[A-Za-z0-9]+", s.lower())

def main(src="data/raw", out="data/processed/chunks.jsonl", max_chars=1000, overlap=100):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as w:
        for p in sorted(Path(src).glob("*.txt")):
            text = p.read_text(encoding="utf-8")
            for idx, chunk in enumerate(chunk_text(text, max_chars, overlap)):
                rec = {"doc_path": str(p), "chunk_id": idx, "text": chunk}
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    ap.add_argument("--out", default="data/processed/chunks.jsonl")
    ap.add_argument("--max_chars", type=int, default=1000)
    ap.add_argument("--overlap", type=int, default=100)
    a = ap.parse_args()
    main(a.src, a.out, a.max_chars, a.overlap)