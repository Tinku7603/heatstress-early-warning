import json

from sentence_transformers import SentenceTransformer

with open("documents/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

model = SentenceTransformer("intfloat/multilingual-e5-small")
vectors = model.encode(["passage: " + c["text"] for c in chunks],
                       normalize_embeddings=True, show_progress_bar=True)

while True:
    question = input("\nSawal (band karne ke liye q): ").strip()
    if question.lower() == "q":
        break
    q = model.encode("query: " + question, normalize_embeddings=True)
    scores = vectors @ q
    for i in scores.argsort()[::-1][:3]:
        c = chunks[i]
        print(f"\n[{c['source']}, page {c['page']}]  score {scores[i]:.2f}")
        print(c["text"])