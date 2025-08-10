import argparse, yaml, os
from src.mini_search.indexers.tfidf_index import build_index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    p = cfg["paths"]; c = cfg["classic"]
    build_index(
        chunks_path=p["chunks_path"],
        index_dir=p["classic_index_dir"],
        stopwords=c["stopwords"],
        stemming=c["stemming"],
        title_boost=c["title_boost"],
        proximity_window=c["proximity_window"]
    )
    print(f"[INDEX] Built classic index at {p['classic_index_dir']}")

if __name__ == "__main__":
    main()
