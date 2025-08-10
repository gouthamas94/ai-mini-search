import argparse, yaml, json
from src.mini_search.indexers.tfidf_index import search

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    p = cfg["paths"]; c = cfg["classic"]

    results = search(
        args.query,
        index_dir=p["classic_index_dir"],
        stopwords=c["stopwords"],
        stemming=c["stemming"],
        title_boost=c["title_boost"],
        proximity_window=c["proximity_window"],
        k=args.k
    )
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['title']}  (score: {r['score']:.3f})")
        print(f"   {r['snippet']}")
        print(f"   [{r['doc_id']}] {r['id']}  pages {r['page_start']}-{r['page_end']}\n")

    # also write a JSON dump for debugging
    with open("last_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
