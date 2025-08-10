import os, argparse, pathlib, re, json
from datetime import date
from mini_search.loaders.pdf_loader import extract_pdf_text
from mini_search.chunkers.heading_chunker import split_by_headings, window_long_sections


def make_id(doc_stub, title, widx):
    t = re.sub(r"[^A-Za-z0-9]+", "_", (title or "").lower()).strip("_") or "section"
    return f"{doc_stub}#{t}" + (f".{widx}" if widx is not None else "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--text-dir", default="data/interim/text")
    ap.add_argument("--out", default="data/processed/chunks.jsonl")
    ap.add_argument("--target-tokens", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=30)
    args = ap.parse_args()

    os.makedirs(args.text_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    today = str(date.today())

    with open(args.out, "w", encoding="utf-8") as out:
        for name in sorted(os.listdir(args.raw_dir)):
            if not name.lower().endswith(".pdf"): continue
            pdf_path = os.path.join(args.raw_dir, name)
            print(f"[INGEST] {pdf_path}")
            text = extract_pdf_text(pdf_path)
            # dump raw .txt for eyeballing
            stub = pathlib.Path(name).stem
            with open(os.path.join(args.text_dir, f"{stub}.txt"), "w", encoding="utf-8") as tf:
                tf.write(text)

            secs = split_by_headings(text)
            wins = window_long_sections(secs, target_tokens=args.target_tokens, overlap=args.overlap)
            for title, content, widx in wins:
                rec = {
                    "id": make_id(stub, title, widx),
                    "doc_id": name,
                    "source_path": pdf_path,
                    "title": title,
                    "section_path": "",
                    "page_start": None,   # simple version; fill later if needed
                    "page_end": None,
                    "content": content.strip(),
                    "created_at": today
                }
                if rec["content"]:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[DONE] wrote {args.out}")

if __name__ == "__main__":
    main()
