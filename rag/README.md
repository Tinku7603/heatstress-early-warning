# HeatSafe AI: a heat-safety assistant for Ahmedabad wards

A chat assistant built on top of a ward-level heat stress early-warning system. It answers questions in English, Hindi and Hinglish, takes forecast numbers from the project's own code, and runs on an 8 GB laptop with no GPU and no paid API.

This is a research prototype. It gives forecasts and general guidance, not medical advice. In an emergency in Ahmedabad, call 108.

## What it can answer

- Forecast for one of 18 covered wards, today or in the next few days
- Morning, lunch, evening or night conditions
- Comparisons, lowest and highest heat ward, city-wide temperature range
- First aid and general heat precautions
- Refusals for other cities, past records and far-off dates

## How it works

Each question goes through these steps in order. The first one that can answer it does.

| Step | File | Job |
|---|---|---|
| 1 | `first_aid.py` | Fixed replies for emergencies and safety questions |
| 2 | `guard.py` | Refuses what the data cannot answer |
| 3 | `hourly.py` | Time-of-day, all-ward and city-wide answers |
| 4 | `intent.py` | Uses E5 embeddings to separate advice and no-data questions |
| 5 | `router.py` | Ward forecast from templates |
| 6 | `agent.py` | Local LLM (`qwen3.5:2b-q4_K_M` in Ollama) with forecast tools |

The design rule is that the model never calculates risk. If it has no tool data, its free-text reply is replaced with a fixed one.

Document retrieval (`make_chunks.py`, `search.py`, `semantic_search.py`, `evaluate.py`) is built and measured but **not yet connected to the chat**. The advice replies are fixed text written from the documents.

## Run it

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install ollama sentence-transformers pypdf rank-bm25 fastapi uvicorn
ollama pull qwen3.5:2b-q4_K_M
python -m uvicorn rag.webchat:app
```

Open http://127.0.0.1:8000.

For the retrieval scripts, put these PDFs in `documents/` (not stored in Git), then run `python rag/make_chunks.py`:

- `ahmedabad_hap.pdf`: Ahmedabad Heat Action Plan, 2019 update
- `mohfw_heat_illness.pdf`: National Action Plan on Heat Related Illnesses, July 2021

The NDMA guideline copy was scanned pages and is not used.

## Results

### Forecast threshold (492 days of ERA5, compared with AMC's 41 °C rule)

| HTSI threshold | Mean lead | Late episodes | AMC days missed | Extra days flagged |
|---|---|---|---|---|
| 60 | 6.8 d | 0 | 0 | 42.1% |
| 65 | 4.4 d | 3 | 4 | 29.7% |
| **70 (used)** | 4.4 d | 9 | 16 | 19.1% |
| 80 | 0.8 d | 21 | 76 | 3.7% |

Days that only the AMC rule flags are shown as a separate official temperature warning. The comparison is against a temperature rule, not health outcomes.

### Retrieval (6 questions, correct page in top 5)

| Method | Score |
|---|---|
| BM25 | 0/6 |
| multilingual-e5-small, first run | 2/6 |
| multilingual-e5-small, after removing forms and adding pamphlet text | 3/6 |

The accepted pages were also updated when the pamphlet text was added, so the last two rows are not a like-for-like comparison.

### Chat answers

| Question set | First run | After fixes on the same set |
|---|---|---|
| 20 development questions | 15/20 | 18/20 |
| 7 informal Hinglish questions | 0/7 | 7/7 |
| **20 AI-generated final questions** | **4/20 pass, 3 partial** | 11/20 pass, 5 partial |

**4/20 is the unseen-test result.** Scores after fixes are on questions the system was tuned on. Answers were marked once by an AI assistant (Claude) and have not been independently checked.

Main finding: keyword rules worked on familiar questions and failed on new ones, mostly because a ward name alone triggered a forecast reply.

Changes made after these runs (conversational replies and city-wide temperature answers) have not been benchmarked.

## Limitations

- No conversation memory: each question must name the ward and day.
- Keyword rules and a small classifier can misread a question.
- First aid and Hindi text have not been reviewed by a clinician.
- Ward positions are approximate and urban-form values are estimates.
- No mortality or hospital data is used.

## Next steps

1. Compare larger local models on a GPU.
2. Let the model interpret questions and choose tools, and compare that with the rules.
3. Connect retrieval (BGE-M3 and a reranker) to the chat, with sources.
4. Test on new questions written by people who have not seen the code.
