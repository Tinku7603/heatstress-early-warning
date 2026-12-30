import json
from pathlib import Path

from pypdf import PdfReader

SIZE, OVERLAP = 900, 150
SKIP = {"mohfw_heat_illness.pdf": range(37, 64)}
chunks = []

for pdf in sorted(Path("documents").glob("*.pdf")):
    reader = PdfReader(pdf)
    empty = 0
    for page_no, page in enumerate(reader.pages, start=1):
        if page_no in SKIP.get(pdf.name, []):
            continue
        text = " ".join((page.extract_text() or "").split())
        if not text:
            empty += 1
            continue
        for start in range(0, len(text), SIZE - OVERLAP):
            chunks.append({"source": pdf.name, "page": page_no,
                           "text": text[start:start + SIZE]})
            if start + SIZE >= len(text):
                break
    print(f"{pdf.name}: {len(reader.pages)} pages, {empty} without text")
with open("rag/extra_text.jsonl", encoding="utf-8") as f:
    chunks += [json.loads(line) for line in f if line.strip()]
with open("documents/chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

print(f"Total chunks: {len(chunks)}")