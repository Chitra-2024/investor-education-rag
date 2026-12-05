import argparse

from src import config
from src.chunker import build_chunks
from src.embedder import build_index, embed_texts, index_dir_for, load_index
from src.loader import load_all
from src.retriever import retrieve
from src.pipeline import load_pipeline

def cmd_build(args):
    chunks = build_chunks(load_all(), args.size, args.overlap, args.mode)
    build_index(chunks, index_dir_for(args.size, args.mode), args.size, args.overlap, args.mode)


def cmd_ask(args):
    vecs, chunks, meta = load_index(index_dir_for(args.size, args.mode))
    query_vec = embed_texts([args.question])[0]
    for rank, r in enumerate(retrieve(query_vec, vecs, chunks, k=args.k), start=1):
        print(f"\n[{rank}] score={r['score']:.3f}  {r['doc']}  p.{r['page']}  (chunk {r['chunk_id']})")
        print(r["text"])

def cmd_answer(args):
    pipe = load_pipeline(args.size, args.mode, k=args.k)
    print(pipe.answer(args.question).model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description="Investor Education RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="build the index")
    b.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    b.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    b.add_argument("--mode", choices=["char", "sentence"], default="char")
    b.set_defaults(func=cmd_build)

    a = sub.add_parser("ask", help="ask a question")
    a.add_argument("question")
    a.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    a.add_argument("--k", type=int, default=config.TOP_K)
    a.add_argument("--mode", choices=["char", "sentence"], default="char")
    a.set_defaults(func=cmd_ask)

    r = sub.add_parser("answer", help="ask a question and get a cited answer")
    r.add_argument("question")
    r.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    r.add_argument("--k", type=int, default=config.TOP_K)
    r.add_argument("--mode", choices=["char", "sentence"], default="char")
    r.set_defaults(func=cmd_answer)
    
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()