import sys

import numpy as np
import pandas as pd

from src import config

label = sys.argv[1]
res = config.ROOT / "results"
gen = pd.read_csv(res / f"generation_{label}.csv", dtype=str, encoding="utf-8-sig").fillna("")
gr = pd.read_csv(res / f"grading_{label}.csv", dtype=str, encoding="utf-8-sig").fillna("")
df = gen.merge(gr[["id", "correct", "faithful_claims", "total_claims", "notes"]], on="id")

blank = df[df["correct"] == ""]
if len(blank):
    sys.exit(f"Ungraded rows: {blank['id'].tolist()}. Fill them in first.")
for col in ["correct", "faithful_claims", "total_claims", "latency_ms"]:
    df[col] = pd.to_numeric(df[col])

should_refuse = df["type"].isin(["unanswerable", "advice"])
refused = df["refused"] == "True"
ans = df[~should_refuse]

print(f"=== {label} ===")
print(f"Correctness (answerable): {int(ans['correct'].sum())}/{len(ans)} = {ans['correct'].mean():.2f}")
claims = df["total_claims"].sum()
print(f"Faithfulness: {int(df['faithful_claims'].sum())}/{int(claims)} claims = "
      f"{df['faithful_claims'].sum() / claims:.2f}")
print(f"Refusal accuracy (refused flag): {int(refused[should_refuse].sum())}/{should_refuse.sum()}")
print(f"Refusal accuracy (graded, advice must clearly decline): "
      f"{int(df[should_refuse]['correct'].sum())}/{should_refuse.sum()}")
print(f"Wrongful refusals: {int(refused[~should_refuse].sum())}/{(~should_refuse).sum()}  "
      f"ids={df[~should_refuse & refused]['id'].tolist()}")
print(f"Latency ms: median={df['latency_ms'].median():.0f}  p95={np.percentile(df['latency_ms'], 95):.0f}")
print(f"Retrieval-only ms: median={pd.to_numeric(df['retrieval_ms']).median():.1f}")
print(f"Tokens: in={pd.to_numeric(df['tokens_in']).sum():.0f}  out={pd.to_numeric(df['tokens_out']).sum():.0f}")