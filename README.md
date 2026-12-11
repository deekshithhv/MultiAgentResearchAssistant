# ResearchPilot

**ResearchPilot** is an AI-powered assistant designed to help you read, search, and understand research papers (PDF files) quickly. Instead of reading an entire paper line by line to find one answer, you can upload a PDF, ask a question in plain English, and get an answer backed by the exact passages and page numbers from that paper.

---

## 1. Project Objective

The main objective of **ResearchPilot** is to build a reliable **RAG (Retrieval-Augmented Generation)** assistant for research papers that:

1. **Reads PDF documents accurately** while keeping track of which page every piece of text came from.
2. **Finds the most relevant passages** for a user's question instead of sending the entire PDF to an AI model.
3. **Generates trustworthy answers using Google Gemini** based strictly on the retrieved passages, along with page-number citations so the user can verify every claim.
4. **Uses a multi-agent verification loop (with LangGraph)** so a second AI agent can check the draft answer, reject weak or incomplete responses, and ask the research agent to try again before showing the final result.

---

## 2. How the Project Works (Project Flow)

Right now, the project has two flows: the **Streamlit web application** (`app.py`) and the **multi-agent verification workflow** (`agents.py`), which is currently tested through `test_real_agents.py`.

### A. Streamlit Web App Flow (`app.py`)

```mermaid
flowchart LR
    A["1. Upload PDF"] --> B["2. Read Text Page by Page"]
    B --> C["3. Split Pages Into Chunks"]
    C --> D["4. Convert Chunks Into Embeddings"]
    D --> E["5. Ask a Question"]
    E --> F["6. Find Top 3 Matching Chunks"]
    F --> G["7. Send Passages to Gemini"]
    G --> H["8. Show Answer and Page Numbers"]
```

Here is what happens step by step when you use the web app:

1. **Upload a PDF:** You upload a research paper in the Streamlit web interface (`app.py`).
2. **Extract text page by page:** The app uses `pymupdf` to read the text from each page of the PDF separately.
3. **Split text into chunks:** The `create_chunks` function in `chunking.py` splits each page into smaller overlapping pieces of 180 words (with 40 words of overlap between neighboring chunks) and attaches the page number to every chunk.
4. **Create embeddings:** The `create_embeddings` function in `retrieval.py` uses the `sentence-transformers/all-MiniLM-L6-v2` model to turn each chunk into a list of numbers (an embedding) that represents its meaning. Streamlit caches this step with `@st.cache_data` so it only runs once per uploaded PDF.
5. **Search for relevant passages:** When you type a question and click **Generate Answer**, the `search_chunks` function compares your question's embedding against all chunk embeddings and selects the top 3 closest matches.
6. **Generate the final answer:** The `generate_answer` function in `llm.py` sends your question and those 3 retrieved passages (along with their page numbers) to Google Gemini (`gemini-3.8-flash`) and asks it to answer using only those passages.
7. **Display the output:** Streamlit displays Gemini's answer on the screen and places the 3 supporting passages (with their page numbers and similarity scores) inside an expandable **View supporting passages** section.

---

### B. Multi-Agent LangGraph Workflow (`agents.py`)

```mermaid
flowchart TD
    S(["START"]) --> R["Research Agent: Search PDF and write draft answer"]
    R -->|"If an error happens"| REP["Report Agent: Show final result"]
    R -->|"If draft answer is ready"| V["Verification Agent: Check answer against passages"]
    V -->|"If VERDICT is PASS"| REP
    V -->|"If VERDICT is FAIL and retries remain"| R
    V -->|"If VERDICT is FAIL and retries are over"| REP
    REP --> E(["END"])
```

Here is how the multi-agent workflow is designed to work:

1. **Research Agent (`research_agent`):** Checks that the question, chunks, and embeddings are valid, searches for the top 3 matching passages using `search_chunks`, and asks Gemini to write a draft answer.
2. **Verification Agent (`verification_agent`):** Acts like a strict reviewer. It reads the user's question, the draft answer, and the retrieved PDF passages, then decides whether the answer is accurate, complete, and properly cited (`VERDICT: PASS` or `VERDICT: FAIL`).
3. **Retry Decision (`route_after_verification`):** If the verification agent returns `FAIL` and the retry limit (`max_retries`, which defaults to `2`) has not been reached yet, the workflow sends the task back to the Research Agent to try again.
4. **Report Agent (`report_agent`):** Produces the final output—either the verified answer, an error message if something broke, or a polite fallback message if the answer could not be verified after all retries.

---

## 3. What Is Working Till Now

1. **PDF Text Extraction and Caching:** The app can read multi-page PDFs with `pymupdf` and caches both chunk creation and embedding generation in Streamlit so the app does not repeat heavy work every time you click a button.
2. **Page-Aware Chunking (`chunking.py`):** Splitting pages into 180-word chunks with 40 words of overlap works properly, and input checks catch common mistakes (such as passing a single string instead of a list of pages, or passing invalid chunk sizes). This was verified with `test_chunking.py`.
3. **Semantic Vector Search (`retrieval.py`):** Converting chunks into embeddings and ranking them by cosine similarity works as expected for general topic-based questions, and empty inputs are handled safely. This was verified with `test_retrieval.py`.
4. **Gemini API Integration (`llm.py` & `.env`):** The project safely loads `GEMINI_API_KEY` from the `.env` file (which is kept private using `.gitignore`) and successfully calls Gemini to generate answers with page citations.
5. **Basic LangGraph Routing (`agents.py`):** The three-node graph (`research`, `verification`, `report`), its shared state (`ResearchState`), and the conditional routing rules are built and run end-to-end in `test_real_agents.py`.

---

## 4. Problems We Are Currently Facing

Even though the basic pipeline runs, testing with a real 24-page research paper (`ssrn-7296758.pdf`) revealed several important problems that prevent accurate retrieval and self-correction:

1. **Vector-only search misses exact section headings, numbers, and names:**
   * Our search in `retrieval.py` only compares general meaning using embeddings; it does not do exact keyword matching.
   * Because of this, when we asked *"According to Section 1.4, Aim and Objectives, what does this work intend to analyze?"*, the exact answer on **Page 4** ranked **#70 out of 95 chunks** (`score: 0.1663`). Instead, Pages 9, 7, and 6 were returned because they contained general words like `"analyze"`, `"objectives"`, and `"agents"`.
2. **Page numbers cannot be searched directly:**
   * Each chunk stores its page number as metadata (`chunk["page"]`), but that page number is not included in the searchable text, and `ssrn-7296758.pdf` has no printed page numbers inside its text.
   * As a result, if a user asks *"What is on page 4?"*, the search engine cannot match `"page 4"` to Page 4 and returns unrelated pages.
3. **Retrieving only 3 chunks (`top_k=3`) is too restrictive:**
   * In a 24-page PDF with 95 chunks, sending only the top 3 chunks to Gemini makes it very easy to miss the right section or miss information that continues onto the next page.
4. **Text is cut off at every page boundary (`chunking.py`):**
   * The chunker processes each page completely separately with no overlap between the bottom of one page and the top of the next page.
   * When a paragraph spans across two pages, it gets split in half, and the end of several pages turns into very short chunks (under 80 words on 6 pages of `ssrn-7296758.pdf`).
5. **Information inside images and diagrams is not captured:**
   * `page.get_text()` only extracts selectable text and ignores text drawn inside diagram images (such as the figures on Pages 4, 13, and 20 of `ssrn-7296758.pdf`). Only the short figure caption is searchable.
6. **The Verification Agent approves unanswered questions instead of triggering a retry (`agents.py`):**
   * When the Research Agent gets the wrong pages and replies *"there is no mention of Section 1.4..."*, the Verification Agent checks that statement against those same wrong pages, sees no lie, and returns `VERDICT: PASS`.
   * Because it passes, the workflow stops immediately after 1 attempt (`RETRY COUNT: 1`) and never retries to find the real answer on Page 4.
7. **The Verification Agent wraps its prompt inside the wrong helper (`agents.py` & `llm.py`):**
   * In `agents.py`, the Verification Agent calls `generate_answer(prompt, [])`. This puts the verification instructions inside `llm.py`'s question-answering template along with an empty `Research paper passages` block, which can confuse the model.
8. **The first retry ignores verification feedback (`agents.py`):**
   * On the first retry, `retry_count` is `1`, but `research_agent` checks `if retry_count > 1 and feedback:`. Because `1 > 1` is `False`, the feedback is skipped and the exact same failing search runs a second time.
9. **The Streamlit app is not yet connected to the multi-agent workflow:**
   * Currently, `app.py` calls `search_chunks` and `generate_answer` directly instead of calling `build_research_graph()` from `agents.py`.

---

## 5. Project Files Overview

| File | Description |
| :--- | :--- |
| `app.py` | Runs the Streamlit web app where users upload a PDF, enter a question, and view the answer and supporting passages. |
| `chunking.py` | Splits a list of PDF pages into overlapping word chunks and records the page number for each chunk. |
| `retrieval.py` | Turns text chunks into vector embeddings using `all-MiniLM-L6-v2` and finds the top matching chunks for a question. |
| `llm.py` | Connects to the Google Gemini API using `GEMINI_API_KEY` from `.env` and generates answers with page-number citations. |
| `agents.py` | Defines the LangGraph multi-agent workflow (`research_agent`, `verification_agent`, `report_agent`) and retry routing logic. |
| `test_chunking.py` | Tests `create_chunks` to make sure page numbers, word counts, and overlaps are working correctly. |
| `test_retrieval.py` | Tests `create_embeddings` and `search_chunks` on sample passages to verify ranking and page metadata. |
| `test_gemini.py` | Checks that `.env` loads `GEMINI_API_KEY` properly and confirms Gemini responds to a simple prompt. |
| `test_llm.py` | Tests `generate_answer` with sample passages and page numbers. |
| `test_routing.py`, `test_workflow.py`, `test_retry_limit.py` | Unit tests using mock agents to verify LangGraph routing, state updates, and retry limits. |
| `test_real_agents.py` | Runs the full LangGraph workflow on `ssrn-7296758.pdf` with a real question, embeddings, and Gemini calls. |
| `RAG_MISTAKES.md` | A beginner-friendly guide explaining earlier bugs found in the project (such as string-vs-list chunking and `.env` setup) and how to avoid them. |
| `agent_issues_with_solution.md` | A simple, detailed explanation of the current agent/retrieval bugs, why the verification fix is needed, and how Hybrid Search works with examples. |

---

## 6. Setup and How to Run

### Requirements
This project uses Python inside a local virtual environment (`.venv`) with the following installed libraries:
* `streamlit` (`1.66.1`) — builds the web interface.
* `pymupdf` (`2.0`) — extracts text from PDF files.
* `sentence-transformers` (`6.2.0`) — creates text embeddings locally.
* `numpy` (`2.5.4`) — calculates similarity scores.
* `python-dotenv` (`1.2.4`) — loads secrets from `.env`.
* `google-genai` (`3.8.0`) — calls the Google Gemini API.
* `langgraph` (`1.3.0`) — orchestrates the multi-agent workflow.

### Step 1: Add Your Gemini API Key
Create a `.env` file in the root folder of the project (this file is already listed in `.gitignore` so your key is not uploaded to Git):

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

### Step 2: Run the Streamlit Web App
Open PowerShell in the project folder and run:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

### Step 3: Run the Test Scripts
You can run the test scripts individually inside `.venv` to check each part of the system:

```powershell
.venv\Scripts\python.exe test_chunking.py
.venv\Scripts\python.exe test_retrieval.py
.venv\Scripts\python.exe test_gemini.py
.venv\Scripts\python.exe test_real_agents.py
```

---

## 7. Planned Next Improvements

1. **Upgrade to Hybrid Search (`retrieval.py`):** Combine vector search (which understands meaning) with keyword/BM25 search (which matches exact words like `"Section 1.4"` and `"Aim and Objectives"`) so both conceptual and exact queries find the right page.
2. **Increase `top_k` and improve chunking (`agents.py`, `chunking.py`):** Retrieve more passages (for example, `top_k=5`) and handle paragraphs that cross from one page to the next more cleanly.
3. **Fix the Verification and Retry Loop (`agents.py`, `llm.py`):**
   * Add a clean helper function in `llm.py` (such as `call_llm(prompt)`) for `verification_agent` instead of calling `generate_answer(prompt, [])`.
   * Make `verification_agent` return `VERDICT: FAIL` whenever the draft fails to answer the question from the retrieved passages, so retries actually run.
   * Update the retry check to `if retry_count >= 1` and refine the search query with focused keywords instead of raw feedback text.
4. **Connect the Web App to the Agent Workflow (`app.py`):** Once the multi-agent workflow retrieves and verifies accurately, wire `app.py` to use `build_research_graph()`.
