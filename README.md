# RAG document assistant, with an agent-style workflow

Ask questions about a 48-page report and get answers drawn **only from the document**, with source pages, a grounding check,
and automatic refusal of off-topic questions. It runs **locally and free**, with no API key needed.

**Notebook:** [`rag_assistant.ipynb`](rag_assistant.ipynb) (the readable source is [`rag_assistant.py`](rag_assistant.py))

## Document
NIST's [AI Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1), a US government publication (free to reuse), in `data/`.

## How it works
```
question → retrieve (embeddings) → router ──(best similarity ≥ threshold)──> generate (LLM) → grounding check → answer + sources
                                     └──(below threshold)──> "I couldn't find this in the document."  (no LLM call)
```
1. **Load and clean** the PDF: remove headers and footers, and re-join words hyphenated across lines.
2. **Chunk** each page into overlapping pieces, keeping the page number.
3. **Embed** the chunks with `all-MiniLM-L6-v2` (384 dimensions) and search by cosine similarity.
4. **Evaluate retrieval** on 10 test questions with known answer pages, comparing TF-IDF keyword search with semantic search at three chunk sizes.
5. **Generate** with a grounded, few-shot prompt, using a local `Qwen2.5-0.5B-Instruct`. Set `GEMINI_API_KEY` to use Gemini instead.
6. **Route through an agent-style workflow:** a shared state, single-purpose nodes and conditional routing, the same ideas as LangGraph, written in plain Python.

## Results
**Retrieval quality** (10 test questions):

| Chunk size | Method | hit@1 | hit@3 | MRR |
|---|---|---|---|---|
| 300 | TF-IDF keywords | 0.5 | 0.7 | 0.58 |
| 300 | Semantic embeddings | 0.6 | 0.9 | 0.73 |
| 600 | TF-IDF keywords | 0.6 | 0.8 | 0.68 |
| 600 | **Semantic embeddings** | **0.8** | **1.0** | 0.88 |
| 1000 | TF-IDF keywords | 0.6 | 0.8 | 0.68 |
| 1000 | Semantic embeddings | 0.8 | 1.0 | **0.90** |

Semantic search beats keyword search at every chunk size. At 600 characters or more, the right page is in the top 3 for every question.

**Off-topic gate:** in-scope questions scored at least 0.42 best similarity, off-topic ones at most 0.12. The threshold was set halfway, at 0.27.

**End-to-end answers** (local 0.5B model):

| Question | Result |
|---|---|
| Four functions of the AI RMF Core? | GOVERN, MAP, MEASURE, MANAGE (p. 25). Grounded, 89% |
| What makes AI trustworthy? | All seven characteristics (p. 17). Grounded, 100% |
| Is the AI RMF mandatory? | Correct ("no"), but an unsupported extra sentence was flagged for review (42%) |
| AI risks vs software risks? | A generic paraphrase, flagged for review (33%) |
| Who won the 2018 World Cup? | Refused without calling the LLM |

The guardrails catch the small model's weaker answers instead of passing them on silently.

**Lessons:**
- Measure retrieval on its own, before generation.
- One worked example in the prompt fixed a wrong answer.
- Attach the sources in code, not by trusting the model to cite them.

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook rag_assistant.ipynb
```
The first run downloads two small open models (about 1 GB in total). Answers take about 20 seconds each on a laptop CPU.
