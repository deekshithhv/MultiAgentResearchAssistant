# ResearchPilot

**ResearchPilot** is an AI-powered assistant that helps you read, search, and understand research papers (PDF files) quickly. Upload a PDF, ask a question in plain English, and get an answer backed by the exact passages and page numbers from that paper. A second AI agent checks every answer against the paper before it is shown.

---

## 1. Project Objective

Build a reliable **RAG (Retrieval-Augmented Generation)** assistant for research papers that:

1. **Reads PDF documents accurately** and keeps track of which page every piece of text came from.
2. **Finds the most relevant passages** using hybrid search (semantic + keyword) instead of sending the whole PDF to an AI model.
3. **Generates answers with Google Gemini** based only on the retrieved passages, with page-number citations so every claim can be checked.
4. **Verifies its own answers** with a multi-agent LangGraph workflow: a verification agent reviews the draft, and the research agent retries with better search hints if the draft is weak or incomplete.

---

## 2. How the Project Works

### A. Preparing the PDF (once per upload)

```mermaid
flowchart LR
    A["Upload PDF"] --> B["Read text page by page"]
    B --> C["Split into overlapping chunks"]
    C --> D["Convert chunks into embeddings"]
```

1. **Extract text** page by page with `pymupdf`.
2. **Chunk** (`chunking.py`): all pages are treated as one continuous stream of words and split into chunks of 180 words with 40 words of overlap. Paragraphs that cross a page break stay together. Each chunk stores its main page (`page`) plus `start_page` and `end_page`.
3. **Embed** (`retrieval.py`): each chunk is converted into a vector with `sentence-transformers/all-MiniLM-L6-v2`. Streamlit caches this step with `@st.cache_data`, so it runs once per uploaded PDF.

### B. Answering a question (multi-agent workflow, used by the web app)

```mermaid
flowchart TD
    S(["START"]) --> R["Research Agent: hybrid search + draft answer"]
    R -->|"error"| REP["Report Agent: final result"]
    R -->|"draft ready"| V["Verification Agent: PASS or FAIL"]
    V -->|"PASS"| REP
    V -->|"FAIL and retries remain"| R
    V -->|"FAIL and retries used up"| REP
    REP --> E(["END"])
```

1. **Research Agent** validates its inputs, runs **hybrid retrieval**, and asks Gemini to write a draft answer using only the retrieved passages. On a retry, it adds the verifier's search keywords to the query and retrieves 2 more passages per retry.
2. **Verification Agent** acts as a strict reviewer. It checks factual accuracy, relevance, completeness, and page references against the retrieved passages. It must fail answers that say information is "missing" or "not found", because the right passage may simply not have been retrieved yet. On `FAIL` it also returns `SEARCH_KEYWORDS` for the next attempt.
3. **Router** (`route_after_verification`) sends `FAIL` back to the Research Agent until `max_retries` (default `2`, so up to 3 attempts) is reached.
4. **Report Agent** returns the verified answer, an error message if something broke, or, when retries run out, the best draft with a clear "could not be fully verified" warning.

### C. Hybrid retrieval (`retrieval.py`)

Two searches run side by side, because each has a blind spot:

| Search | Strength | Weakness |
| :--- | :--- | :--- |
| **Semantic (embeddings, cosine similarity)** | Understands meaning and paraphrases | Misses exact terms like "Section 1.4" |
| **Keyword (BM25)** | Matches exact words and numbers | Misses synonyms |

- The two rankings are merged with **Reciprocal Rank Fusion (RRF)**: each chunk earns `1 / (60 + rank)` from each ranking, and the points are added.
- **Query-aware boosts:** if the question names a page ("page 4") or a section ("Section 1.4"), chunks on that page or containing that section number get an extra score, because that is an exact reference.
- The tokenizer keeps section numbers whole (`1.4`, not `1` and `4`), removes filler words, and applies light plural stemming.

---

## 3. Results on a Real Paper

Tested on a real 24-page paper (`ssrn-7296758.pdf`, 90 chunks).

**Retrieval (rank of the correct page, out of 90 chunks):**

| Question | Vector search only | Hybrid search |
| :--- | :--- | :--- |
| "According to Section 1.4, Aim and Objectives, what does this work intend to analyze?" | 40 | **1** |
| "What is on page 4?" | 65 | **1** |

**End-to-end answers:**

| Question type | Outcome |
| :--- | :--- |
| Section lookup (Section 1.4) | Correct, cited page 4, verified on the first attempt |
| List lookup (databases used for the review) | All 8 databases listed, pages 5 and 7, verified on the first attempt |
| Meaning-based ("Why can adding more agents make quality worse?") | Correct, key points from page 18, verified on the first attempt |
| Information not in the paper ("How many papers were included?") | Did not invent a number; retried 3 times and returned the answer flagged as not fully verified |
| Broad question (limitations of multi-agent development) | Accurate but incomplete: it missed some points from page 17 |

These are manual checks on a small set of questions on one paper, not a formal benchmark.

---

## 4. Reliability Features

- **Input validation** in every agent, with errors passed through the shared state to the Report Agent.
- **Retry with backoff for Gemini errors:** temporary errors (503 overloaded, per-minute 429 rate limits) are retried after 2s, 4s and 8s.
- **Daily-quota detection:** if the free-tier daily quota is exhausted, `llm.py` fails fast with a clear message instead of retrying.
- **Configurable model:** set `GEMINI_MODEL` in `.env` to change the model without editing code (free-tier quotas are counted per model).
- **Answers survive Streamlit reruns:** the latest result is kept in `st.session_state`.

---

## 5. Project Files Overview

| File | Description |
| :--- | :--- |
| `app.py` | Streamlit web app: upload a PDF, ask a question, and view the answer, verification status, supporting passages, and verifier feedback. Runs the full LangGraph workflow. |
| `chunking.py` | Splits PDF pages into overlapping word chunks (continuous across page breaks) with page metadata. |
| `retrieval.py` | Embeddings, vector search, BM25 keyword search, Reciprocal Rank Fusion, and page and section boosts. |
| `llm.py` | Gemini access: `generate_answer` (RAG answers with citations) and `call_llm` (plain prompts, used by the verifier), with backoff and quota handling. |
| `agents.py` | The LangGraph workflow: `research_agent`, `verification_agent`, `report_agent`, and the retry routing. |
| `test_chunking.py` | Tests `create_chunks` (page numbers, word counts, overlaps, input checks). |
| `test_retrieval.py` | Tests `create_embeddings` and `search_chunks` on sample passages. |
| `test_gemini.py` | Checks that `.env` loads `GEMINI_API_KEY` and that Gemini responds. |
| `test_llm.py` | Tests `generate_answer` with sample passages and page numbers. |
| `test_routing.py`, `test_workflow.py`, `test_retry_limit.py` | Unit tests with mock agents for LangGraph routing, state updates, and retry limits. |
| `test_hybrid_rank.py` | Compares the rank of a target page under vector-only and hybrid search. |
| `test_real_agents.py` | Runs the full workflow on `ssrn-7296758.pdf` with one real question and prints passages, scores, answer, and verifier feedback. |
| `test_all_questions.py` | Asks several different questions through the full workflow and prints the answers (no expected answers stored). |

---

## 6. Setup and How to Run

### Requirements
Python in a local virtual environment (`.venv`) with:
* `streamlit`: web interface
* `pymupdf`: PDF text extraction
* `sentence-transformers`: local embeddings
* `numpy`: similarity scores
* `rank-bm25`: keyword (BM25) search
* `python-dotenv`: loads secrets from `.env`
* `google-genai`: Gemini API
* `langgraph`: multi-agent workflow

```powershell
pip install streamlit pymupdf sentence-transformers numpy rank-bm25 python-dotenv google-genai langgraph
```

### Step 1: Add your Gemini API key
Create a `.env` file in the project root (it is listed in `.gitignore`, so it is not uploaded to Git):

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
# Optional: use a different model
# GEMINI_MODEL=model_name_here
```

### Step 2: Run the web app
```powershell
.venv\Scripts\streamlit.exe run app.py
```

### Step 3: Run the tests
```powershell
.venv\Scripts\python.exe test_chunking.py
.venv\Scripts\python.exe test_retrieval.py
.venv\Scripts\python.exe test_hybrid_rank.py
.venv\Scripts\python.exe test_real_agents.py
.venv\Scripts\python.exe test_all_questions.py        # all questions
.venv\Scripts\python.exe test_all_questions.py 3      # only question 3
```

> **Note:** the Gemini free tier has a small daily request limit per model. Each question uses at least 2 Gemini calls (answer + verification), and more when it retries.

---

## 7. Known Limitations

1. **Text inside figures and diagrams is not read.** `page.get_text()` only extracts selectable text, so only figure captions are searchable.
2. **Broad "list everything" questions can miss passages** because only a fixed number of chunks (5 on the first attempt) is sent to Gemini.
3. **The verifier is an LLM and can be wrong.** It can approve an incomplete answer.
4. **Honest "not in the paper" answers end up flagged as unverified**, because the verifier treats "not found" as a possible retrieval miss, and the system spends up to 3 attempts before giving up.
5. **Query boosts only help when the question names a page or section.** Vague questions rely on plain hybrid ranking.
6. **One PDF at a time**, with embeddings held in memory.

---

## 8. Planned Next Improvements

1. **Reranker** (cross-encoder) to re-score the top 20 or so candidates, which should help broad questions.
2. **OCR or a vision model** for text inside figures and diagrams.
3. **A dedicated "not in document" verdict**, so honest "the paper doesn't say" answers are not flagged as unverified.
4. **Query decomposition** for broad, multi-part questions.
5. **Evaluation set with metrics** (retrieval hit rate, answer correctness) instead of manual checks.
6. **Vector database** (FAISS or Chroma) and multi-document support.
