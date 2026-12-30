import json
import re

from rank_bm25 import BM25Okapi


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


with open("documents/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

index = BM25Okapi([words(c["text"]) for c in chunks])

while True:
    question = input("\nSawal (band karne ke liye q): ").strip()
    if question.lower() == "q":
        break
    scores = index.get_scores(words(question))
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:3]
    if scores[best[0]] <= 0:
        print("Kuch nahi mila.")
        continue
    for i in best:
        c = chunks[i]
        print(f"\n[{c['source']}, page {c['page']}]  score {scores[i]:.1f}")
        print(c["text"][:300])