import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config
from src.evaluate import load_gold
from src.pipeline import load_pipeline


def main():
    ap = argparse.ArgumentParser(description="Run all gold questions through the pipeline")
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--mode", choices=["char", "sentence"], default="char")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between questions")
    args = ap.parse_args()

    label = f"{args.mode}{args.size}_k{args.k}"
    out_dir = config.ROOT / "results"
    jsonl = out_dir / f"generation_{label}.jsonl"

    # Resume: keep rows that worked, redo rows that failed with an LLM error
    done = {}
    if jsonl.exists():
        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["refusal_reason"] != "llm_error":
                    done[row["id"]] = row
    with open(jsonl, "w", encoding="utf-8") as f:
        for row in done.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    gold = load_gold()
    pipe = load_pipeline(args.size, args.mode, k=args.k)
    consecutive_errors = 0
    with open(jsonl, "a", encoding="utf-8") as f:
        for _, g in gold.iterrows():
            if g["id"] in done:
                continue
            resp = pipe.answer(g["question"])
            m = pipe.last_meta
            row = {
                "id": g["id"],
                "type": g["type"],
                "question": g["question"],
                "gold_answer": g["gold_answer"],
                "answer": resp.answer,
                "refused": resp.refused,
                "refusal_reason": resp.refusal_reason,
                "citations": "; ".join(f"{c.doc} p.{c.page}" for c in resp.citations),
                "cited_text": " ||| ".join(pipe.chunks[c.chunk_id]["text"] for c in resp.citations),
                "latency_ms": round(resp.latency_ms),
                "retrieval_ms": round(m["retrieval_ms"], 1),
                "tokens_in": m["tokens_in"],
                "tokens_out": m["tokens_out"],
                "top_score": round(m["top_score"], 3),
            }
            done[g["id"]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"Q{g['id']:>2} {g['type']:<12} refused={resp.refused!s:<5} "
                  f"{row['refusal_reason'] or '':<20} {row['latency_ms']} ms")
            if row["refusal_reason"] == "llm_error":
                print("     ", m.get("error", ""))
            consecutive_errors = consecutive_errors + 1 if row["refusal_reason"] == "llm_error" else 0
            if consecutive_errors >= 3:
                print("\nStopping: 3 LLM errors in a row. Fix the cause, then re-run the same command.")
                break
            if args.pause:
                time.sleep(args.pause)

    df = pd.DataFrame([done[i] for i in gold["id"] if i in done])
    df.to_csv(out_dir / f"generation_{label}.csv", index=False, encoding="utf-8-sig")

    should_refuse = df["type"].isin(["unanswerable", "advice"])
    print(f"\n=== {label} ===")
    print(f"Refusal accuracy (unanswerable + advice): "
          f"{df[should_refuse]['refused'].sum()}/{should_refuse.sum()}")
    print(f"Wrongful refusals (answerable questions): "
          f"{df[~should_refuse]['refused'].sum()}/{(~should_refuse).sum()}")
    print(f"Latency ms  median={df['latency_ms'].median():.0f}  "
          f"p95={np.percentile(df['latency_ms'], 95):.0f}")
    print(f"Retrieval-only ms  median={df['retrieval_ms'].median():.1f}")
    print(f"Tokens  in={df['tokens_in'].sum()}  out={df['tokens_out'].sum()}")
    print(f"Pipeline stats (this run only): {pipe.stats}")
    if (df["refusal_reason"] == "llm_error").any():
        print("WARNING: some rows failed with llm_error. Re-run the same command to retry them.")


if __name__ == "__main__":
    main()