"""Run every benchmark question and save the replies for manual marking."""
import csv
import sys
import time

from rag.agent import respond

name = sys.argv[1] if len(sys.argv) > 1 else "questions"

with open(f"benchmark/{name}.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

with open(f"benchmark/{name}_results.csv", "w", encoding="utf-8-sig", newline="") as f:
    out = csv.writer(f)
    out.writerow(["id", "question", "expected", "answered_by", "reply",
                  "seconds", "pass"])
    for row in rows:
        q, start = row["question"], time.time()
        reply, by = respond(q)
        out.writerow([row["id"], q, row["expected_behaviour"], by, reply,
                      round(time.time() - start), ""])
        f.flush()
        print(f"sawal {row['id']} done ({by})")
