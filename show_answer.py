import sys

import pandas as pd

from src import config

label, qid = sys.argv[1], sys.argv[2]   # e.g. char800_k5 25
df = pd.read_csv(config.ROOT / "results" / f"generation_{label}.csv",
                 dtype=str, encoding="utf-8-sig").fillna("")
r = df[df["id"] == qid].iloc[0]

print(f"Q{r['id']} ({r['type']})  top_score={r['top_score']}  refused={r['refused']} {r['refusal_reason']}")
print(f"\nQUESTION:    {r['question']}")
print(f"GOLD ANSWER: {r['gold_answer']}")
print(f"\nSYSTEM ANSWER: {r['answer']}")
print(f"CITATIONS:   {r['citations']}")
for i, t in enumerate(r["cited_text"].split(" ||| "), start=1):
    if t:
        print(f"\n--- cited passage {i} ---\n{t}")