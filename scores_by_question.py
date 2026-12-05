import sys

from src.embedder import embed_texts, index_dir_for, load_index
from src.evaluate import load_gold
from src.retriever import retrieve

mode = sys.argv[1] if len(sys.argv) > 1 else "char"
vecs, chunks, _ = load_index(index_dir_for(800, mode))
gold = load_gold()
qvecs = embed_texts(gold["question"].tolist())
gold["top_score"] = [retrieve(q, vecs, chunks, k=1)[0]["score"] for q in qvecs]
gold["q"] = gold["question"].str[:55]

print(gold[["id", "type", "top_score", "q"]]
      .sort_values("top_score").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print()
print(gold.groupby("type")["top_score"].agg(["min", "median", "max"]).round(3))