# %% [markdown]
# # A RAG assistant that answers questions from a long report, with citations
#
# **Problem:** an LLM on its own can make things up (hallucinate), and it hasn't read *your* documents.
# **Retrieval-augmented generation (RAG)** first finds the relevant passages, then has the model answer **only from them**, citing where each fact came from.
#
# **Document:** NIST's *AI Risk Management Framework (AI RMF 1.0)*, 48 pages (a US government publication, free to reuse), in `data/`.
#
# **Everything runs locally and free:** a small open embedding model for search, and a small open LLM (Qwen2.5-0.5B-Instruct) for answers.
# If a `GEMINI_API_KEY` environment variable is set, the notebook uses Gemini for the answers instead.
#
# **Steps:**
# 1. Load and clean the PDF.
# 2. Chunk it, with overlap.
# 3. Embed the chunks and search them.
# 4. **Measure retrieval quality** with a test set, comparing chunk sizes and keyword vs semantic search.
# 5. Generate grounded answers with page citations.
# 6. Wrap everything in a small **agent-style workflow**, with a shared state and conditional routing that refuses out-of-scope questions without calling the LLM.

# %%
import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pypdf import PdfReader

sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 120)

reader = PdfReader("data/NIST.AI.100-1.pdf")
pages = []
for i, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    text = text.replace("NIST AI 100-1 AI RMF 1.0", " ")
    text = re.sub(r"Page \d+\s*$", " ", text.strip())
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # join words split across lines: "trustwor-\nthy"
    text = re.sub(r"\s+", " ", text).strip()
    pages.append({"page": i, "text": text})
pages = pd.DataFrame(pages)
pages["chars"] = pages["text"].str.len()
print(f"{len(pages)} pages, {pages['chars'].sum():,} characters")
pages.head(3)

# %% [markdown]
# ## 1. Chunking
# A whole page is too much text for precise search, and a single sentence is too little context. We cut each page into
# **overlapping chunks**, so a sentence cut at a boundary still appears whole in the next chunk. Each chunk keeps its **page number** for citations.
# Chunk size is measured in **characters** (about 4–5 characters per word).

# %%
def chunk_pages(pages, size=600, overlap=100):
    chunks = []
    for _, row in pages.iterrows():
        text, start = row["text"], 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):                      # end on a word boundary
                space = text.rfind(" ", start + size // 2, end)
                end = space if space > 0 else end
            piece = text[start:end].strip()
            if len(piece) > 80:
                chunks.append({"page": row["page"], "text": piece})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return pd.DataFrame(chunks)

chunks = chunk_pages(pages)
print(len(chunks), "chunks of about 600 characters")
chunks.sample(3, random_state=1)

# %% [markdown]
# ## 2. Embeddings and semantic search
# Each chunk becomes a 384-number **embedding** (model `all-MiniLM-L6-v2`), so chunks with similar *meaning* end up close together,
# even when they use different words. A question is embedded the same way, and we take the chunks with the highest **cosine similarity**.
# With normalised vectors, cosine similarity is just a dot product. A vector database like FAISS does the same thing faster at scale.

# %%
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed(texts):
    return embedder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)

def build_index(chunks):
    return embed(chunks["text"])

def search(question, chunks, vectors, k=3):
    q = embed([question])[0]
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return chunks.iloc[top].assign(score=scores[top]).reset_index(drop=True)

vectors = build_index(chunks)
print("index shape:", vectors.shape)
search("What are the four functions of the AI RMF Core?", chunks, vectors)

# %% [markdown]
# ## 3. Is retrieval actually good? Build a test set and measure it
# You can't improve what you don't measure. Below are 10 questions written from the report, each with the PDF page(s) where the answer is.
# - **hit@k:** the share of questions where a correct page appears in the top *k* results.
# - **MRR** (mean reciprocal rank): rewards putting the right page first. 1.0 is perfect.

# %%
TEST = [
    ("What are the four functions of the AI RMF Core?", {8, 25}),
    ("Which characteristics make an AI system trustworthy?", {8, 17}),
    ("How does the framework define risk?", {9}),
    ("What is the definition of reliability for an AI system?", {18}),
    ("Which function is cross-cutting and applies throughout the others?", {25, 27}),
    ("What tradeoffs can arise between trustworthiness characteristics?", {17, 18}),
    ("What is the difference between a current profile and a target profile?", {38}),
    ("What does the MEASURE function do?", {33}),
    ("Is using the AI RMF mandatory for organizations?", {7}),
    ("How are AI risks different from traditional software risks?", {43, 44}),
]

def evaluate(search_fn, k=3):
    hits1, hitsk, rr = [], [], []
    for q, good in TEST:
        res = search_fn(q, k=k)
        ranks = [i + 1 for i, p in enumerate(res["page"]) if p in good]
        hits1.append(bool(ranks) and ranks[0] == 1)
        hitsk.append(bool(ranks))
        rr.append(1 / ranks[0] if ranks else 0)
    return {"hit@1": np.mean(hits1), f"hit@{k}": np.mean(hitsk), "MRR": np.mean(rr)}

# %% [markdown]
# ### Keyword search (TF-IDF) vs semantic search, across chunk sizes

# %%
from sklearn.feature_extraction.text import TfidfVectorizer

rows = []
for size in [300, 600, 1000]:
    ch = chunk_pages(pages, size=size, overlap=size // 6)
    vec = build_index(ch)
    tfv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(ch["text"])
    tf_mat = tfv.transform(ch["text"])

    def tfidf_search(q, k=3, ch=ch, tfv=tfv, tf_mat=tf_mat):
        s = (tf_mat @ tfv.transform([q]).T).toarray().ravel()
        top = np.argsort(-s)[:k]
        return ch.iloc[top].assign(score=s[top]).reset_index(drop=True)

    def sem_search(q, k=3, ch=ch, vec=vec):
        return search(q, ch, vec, k)

    rows.append({"chunk size": size, "method": "TF-IDF keywords", "chunks": len(ch), **evaluate(tfidf_search)})
    rows.append({"chunk size": size, "method": "Semantic embeddings", "chunks": len(ch), **evaluate(sem_search)})

retrieval = pd.DataFrame(rows)
retrieval.round(2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, metric in zip(axes, ["hit@1", "MRR"]):
    sns.barplot(data=retrieval, x="chunk size", y=metric, hue="method", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(metric)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Generating grounded answers
# The prompt does three jobs:
# 1. It gives the retrieved chunks as **sources**, each labelled with its page.
# 2. It instructs the model to answer **only from those sources**, and to say so if the answer isn't there.
# 3. It includes **one worked example** (few-shot prompting). Small models follow an example far better than instructions alone.
#    In testing, this one example turned a wrong answer ("not explicitly stated whether it must be used") into the correct one ("not mandatory").
#
# A 0.5B model rarely writes page citations reliably, so the workflow **attaches the source pages itself**.
# That's common practice in production RAG systems.

# %%
SYSTEM = (
    "You answer questions about a document using ONLY the numbered sources given. "
    "Keep answers to 1-3 sentences. If the sources do not answer the question, reply exactly: "
    "I couldn't find this in the document."
)
EXAMPLE = [
    {"role": "user", "content": "Sources:\n[p. 14] The AI RMF is intended to be used by AI actors across the AI lifecycle and dimensions.\n\n"
                                "Question: Who is the intended audience of the framework?"},
    {"role": "assistant", "content": "The framework is meant for AI actors across the whole AI lifecycle."},
]

def make_prompt(question, hits):
    context = "\n".join(f"[p. {r.page}] {r.text}" for r in hits.itertuples())
    return f"Sources:\n{context}\n\nQuestion: {question}"

if os.environ.get("GEMINI_API_KEY"):
    from google import genai
    client = genai.Client()
    MODEL_NAME = "gemini-2.5-flash"
    def generate(question, hits):
        prompt = f"{EXAMPLE[0]['content']}\nAnswer: {EXAMPLE[1]['content']}\n\n{make_prompt(question, hits)}\nAnswer:"
        r = client.models.generate_content(model=MODEL_NAME, contents=prompt,
                                           config={"system_instruction": SYSTEM, "temperature": 0})
        return r.text.strip()
else:
    from transformers import pipeline
    import torch
    torch.manual_seed(0)
    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct (local)"
    llm = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", device="cpu")
    def generate(question, hits):
        msgs = [{"role": "system", "content": SYSTEM}, *EXAMPLE, {"role": "user", "content": make_prompt(question, hits)}]
        out = llm(msgs, max_new_tokens=140, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()

print("Answer model:", MODEL_NAME)

# %% [markdown]
# ## 5. An agent-style workflow: shared state plus conditional routing
# The same ideas as LangGraph, in plain Python so every step is visible:
# - A **state** dictionary is the shared memory that every step reads and writes.
# - **Nodes** do one job each: retrieve, generate, check grounding.
# - A **router** decides the next step. If even the best chunk is not similar enough, the question is out of scope, so we
#   answer "not found" **without calling the LLM**, which saves time and money and avoids an invented answer.
#
# First, pick the similarity **threshold** from data: compare the best score for in-scope test questions with clearly off-topic ones.

# %%
OFF_TOPIC = [
    "What is the capital of Australia?",
    "How do I bake sourdough bread at home?",
    "Who won the 2018 FIFA World Cup?",
    "What is the boiling point of water in Fahrenheit?",
]
best_in = [search(q, chunks, vectors, k=1)["score"][0] for q, _ in TEST]
best_out = [search(q, chunks, vectors, k=1)["score"][0] for q in OFF_TOPIC]
THRESHOLD = round((min(best_in) + max(best_out)) / 2, 2)
print(f"in-scope best scores:  min {min(best_in):.2f}, mean {np.mean(best_in):.2f}")
print(f"off-topic best scores: max {max(best_out):.2f}, mean {np.mean(best_out):.2f}")
print("Chosen threshold:", THRESHOLD)

plt.figure(figsize=(7, 2.6))
plt.scatter(best_in, [1] * len(best_in), s=60, label="in-scope questions")
plt.scatter(best_out, [0] * len(best_out), s=60, label="off-topic questions")
plt.axvline(THRESHOLD, color="red", ls="--", label=f"threshold {THRESHOLD}")
plt.yticks([0, 1], ["off-topic", "in-scope"]); plt.xlabel("best chunk similarity"); plt.legend(fontsize=8, loc="center right")
plt.tight_layout()
plt.show()

# %%
def node_retrieve(state):
    state["hits"] = search(state["question"], chunks, vectors, k=3)
    state["best_score"] = float(state["hits"]["score"][0])
    state["trace"].append(f"retrieve: best similarity {state['best_score']:.2f} (pages {sorted(set(state['hits']['page']))})")
    return state

def route_after_retrieve(state):
    return "generate" if state["best_score"] >= THRESHOLD else "not_found"

def node_not_found(state):
    state["answer"] = "I couldn't find this in the document."
    state["trace"].append("not_found: below threshold, so the LLM was not called")
    return state

def node_generate(state):
    t0 = time.time()
    state["answer"] = generate(state["question"], state["hits"])
    state["trace"].append(f"generate: {MODEL_NAME}, {time.time() - t0:.1f}s")
    return state

STOPWORDS = set("""a an the and or of to in on for with is are was were be been by as at it its this that these those
from such can may also which their they them than into about over more most other some any each not no""".split())

def content_words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}

def node_check_grounding(state):
    # Share of the answer's content words that appear in the retrieved sources: a cheap faithfulness check.
    words = content_words(state["answer"])
    source = content_words(" ".join(state["hits"]["text"]))
    state["grounding"] = len(words & source) / max(len(words), 1)
    state["grounded"] = state["grounding"] >= 0.7
    state["sources"] = sorted(set(int(p) for p in state["hits"]["page"]))
    state["trace"].append(f"check: {state['grounding']:.0%} of answer words found in sources -> "
                          f"{'grounded' if state['grounded'] else 'NEEDS HUMAN REVIEW'}")
    return state

def run(question):
    state = {"question": question, "trace": []}
    state = node_retrieve(state)
    if route_after_retrieve(state) == "generate":
        state = node_check_grounding(node_generate(state))
    else:
        state = node_not_found(state)
    return state

# %%
DEMO = [
    "What are the four functions of the AI RMF Core?",
    "Which characteristics make an AI system trustworthy?",
    "Is using the AI RMF mandatory for organizations?",
    "How are AI risks different from traditional software risks?",
    "Who won the 2018 FIFA World Cup?",
]
results = []
for q in DEMO:
    s = run(q)
    results.append(s)
    print("Q:", q)
    print("A:", s["answer"])
    if "sources" in s:
        print("   Sources: " + ", ".join(f"p. {p}" for p in s["sources"]))
    for t in s["trace"]:
        print("   ·", t)
    print()

# %% [markdown]
# ## 6. Summary of the run

# %%
summary = pd.DataFrame([{
    "question": s["question"],
    "best similarity": round(s["best_score"], 2),
    "route": "answered" if "grounding" in s else "refused (no LLM call)",
    "sources": ", ".join(f"p. {p}" for p in s.get("sources", [])) or "-",
    "grounding": f"{s['grounding']:.0%}" if "grounding" in s else "-",
} for s in results])
summary

# %% [markdown]
# ## Reading the results
# - **Correct and grounded:** the four core functions and the seven trustworthiness characteristics, answered almost word for word from pages 25 and 17.
# - **Correct but flagged:** "Is it mandatory?" The answer (no) matches page 7, which calls the framework *voluntary*. But the model added a sentence that isn't in the sources, so the grounding check sent it for human review.
# - **Flagged:** the AI-vs-software answer is a loose, generic paraphrase rather than the specific list in Appendix B (page 43). The check caught it.
# - **Refused:** the off-topic question never reached the LLM.
#
# So the guardrails do their job: a small model's weaker answers are caught, not silently passed on. A stronger model (for example Gemini) would pass the check more often.

# %% [markdown]
# ## Takeaways
# - **Measure retrieval separately from generation.** If the right page isn't retrieved, no prompt can fix the answer.
# - Semantic embeddings find passages by meaning. TF-IDF needs the exact words. The test set shows how they compare on this document, and how chunk size changes the results.
# - The prompt keeps the model **grounded**: answer only from the sources, and admit when the answer isn't there.
#   **One worked example** in the prompt made a big difference for a small model.
# - A similarity **threshold** in the router refuses off-topic questions before any LLM call.
# - The workflow **attaches source pages itself**, and a **grounding check** flags answers whose wording isn't supported by the sources.
#   That's a cheap guardrail, and a natural place for a human review step in a real system.
# - A 0.5-billion-parameter local model keeps this free and private but writes simply. Setting `GEMINI_API_KEY` swaps in a much stronger model with no other changes.
