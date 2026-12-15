import sys

import pandas as pd

from src import config

label = sys.argv[1]   # e.g. char800_k5
gen = pd.read_csv(config.ROOT / "results" / f"generation_{label}.csv",
                  dtype=str, encoding="utf-8-sig").fillna("")
out = config.ROOT / "results" / f"grading_{label}.csv"
if out.exists():
    sys.exit(f"{out} already exists. Not overwriting your grades.")

rows = []
for _, r in gen.iterrows():
    should_refuse = r["type"] in ("unanswerable", "advice")
    refused = r["refused"] == "True"
    correct, faithful, total, note = "", "", "", ""
    if refused:  # nothing to grade for faithfulness, so the rule decides
        correct = "1" if should_refuse else "0"
        faithful, total = "0", "0"
        note = "refused: " + r["refusal_reason"]
    rows.append({"id": r["id"], "type": r["type"], "correct": correct,
                 "faithful_claims": faithful, "total_claims": total, "notes": note})
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print(f"Created {out}. Fill in the blank cells.")