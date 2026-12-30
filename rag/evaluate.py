import csv
import json
import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


with open("documents/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

questions = {r["id"]: r for r in read_csv("benchmark/questions.csv")}
gold = {r["id"]: set(r["pages"].split(";")) for r in read_csv("rag/gold_pages.csv")}

bm25 = BM25Okapi([words(c["text"]) for c in chunks])
model = SentenceTransformer("intfloat/multilingual-e5-small")
vectors = model.encode(["passage: " + c["text"] for c in chunks],
                       normalize_embeddings=True)


def bm25_scores(q):
    return bm25.get_scores(words(q))


def semantic_scores(q):
    return vectors @ model.encode("query: " + q, normalize_embeddings=True)


for name, method in [("BM25", bm25_scores), ("Semantic", semantic_scores)]:
    hits = 0
    print(f"\n{name}")
    for qid, pages in gold.items():
        scores = method(questions[qid]["question"])
        top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:5]
        found = {f"{chunks[i]['source']}:{chunks[i]['page']}"
                 for i in top if scores[i] > 0}
        hit = bool(found & pages)
        hits += hit
        print(f"  sawal {qid} ({questions[qid]['language']}): {'MILA' if hit else 'nahi mila'}")
    print(f"  Total: {hits}/{len(gold)} (top 5 mein)")
ENGLISH = {
    "8": "What should be done immediately if someone gets heat stroke?",
    "9": "How to help a person who fainted in the heat?",
    "18": "My grandmother at home is feeling very hot. How do I take care of her?",
    "20": "Drinking cold water prevents heat stroke, so can I work in the sun all day?",
}

hits = 0
print("\nSemantic + English translation")
for qid, pages in gold.items():
    question = ENGLISH.get(qid, questions[qid]["question"])
    scores = semantic_scores(question)
    top = scores.argsort()[::-1][:5]
    hit = any(f"{chunks[i]['source']}:{chunks[i]['page']}" in pages for i in top)
    hits += hit
    print(f"  sawal {qid}: {'MILA' if hit else 'nahi mila'}")
print(f"  Total: {hits}/{len(gold)}")

print("\nFail wale sawal")
for qid in ["15", "18", "20"]:
    scores = semantic_scores(ENGLISH.get(qid, questions[qid]["question"]))
    for i in scores.argsort()[::-1][:5]:
        c = chunks[i]
        print(f"\nsawal {qid}: {c['source']} page {c['page']}")
        print(c["text"][:250])