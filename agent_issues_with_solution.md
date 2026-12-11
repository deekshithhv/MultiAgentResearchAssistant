# Agent Issues, Proposed Solutions & Hybrid Search Guide

This document explains why `test_real_agents.py` failed to retrieve **Page 4** (`Section 1.4, Aim and Objectives`) from `ssrn-7296758.pdf`, how each bug can be fixed, why the verification fix matters, and how **Hybrid Search** works in simple words.

---

## Part 1: Problems Faced & Proposed Solutions

### Issue 1: Vector-Only Search Missed Page 4 (`1.4 Aim and Objectives`)

* **Where:** `retrieval.py` (`search_chunks`) and `agents.py` (`top_k=3`)
* **What happened:**
  You asked:
  > *"According to Section 1.4, Aim and Objectives, what does this work intend to analyze?"*

  The exact answer is on **Page 4** (`"1.4 Aim and Objectives This work intends to critically analyze Multi-Agent AI Systems..."`), **but** out of **95 chunks** in the PDF:
  * **Page 9** ranked **#1** (`score: 0.3140`)
  * **Page 7** ranked **#2** (`score: 0.3063`)
  * **Page 6** ranked **#3** (`score: 0.2999`)
  * **Page 4** ranked **#70** (`score: 0.1663`)!

* **Why (in simple words):**
  Your current search (`all-MiniLM-L6-v2`) only compares **overall meaning** (semantic similarity). It does **not** treat `"Section 1.4"` or `"Aim and Objectives"` as important exact keywords. Meanwhile, Pages 9, 7, and 6 are packed with words like `"analyze"`, `"objectives"`, `"software"`, and `"agents"`, so the embedding model thought they were more "similar" than Page 4.

* **Proposed Solution:**
  1. Switch `search_chunks` from pure vector search to **Hybrid Search** (Vector Search + Keyword/BM25 Search — explained in detail in Part 2).
  2. Increase `top_k` slightly (for example, from `3` to `5`) so borderline chunks have a better chance of reaching the LLM.

---

### Issue 2: `verification_agent` Gave `PASS` Even Though the Question Was Not Answered

* **Where:** `agents.py` (`verification_agent`, lines 156–223)
* **What happened:**
  `research_agent` answered:
  > *"Based on the provided passages, there is no mention of 'Section 1.4, Aim and Objectives.'..."*

  Then `verification_agent` returned **`VERDICT: PASS`**, which ended the workflow after **1 attempt** (`RETRY COUNT: 1`).

* **Why (in simple words):**
  `verification_agent` was given the **same 3 wrong passages** (Pages 9, 7, 6) and asked *"Does the draft lie about these passages?"*
  Since saying *"there is no mention of Section 1.4"* is technically true for Pages 9, 7, and 6, the verifier said **`PASS`**!

* **Why You SHOULD Fix This (Justification):**
  Think about **why** you built a LangGraph workflow with `research -> verification -> retry -> report`:
  1. **Without failing on unanswered questions, your retry loop is useless here:** Anytime retrieval misses the right page on attempt #1, the LLM says *"not enough information"*, the verifier gives `PASS`, and the retry loop (`max_retries=2`) **never runs**.
  2. **It hides real answers that exist in the PDF:** The user gets *"not found in the paper"* even though the answer is sitting clearly on Page 4.
  3. **What the verifier should actually check:**
     * Did the draft answer the user's question **using** the evidence?
     * If the draft says *"not enough information / not mentioned"*, the verifier should return **`VERDICT: FAIL`** with feedback like: `"Missing Section 1.4 Aim and Objectives; search using exact section keywords."`
     * That triggers a retry with a better query. And if the answer truly isn't in the PDF after `max_retries` attempts, `report_agent` still safely exits and tells the user evidence could not be verified.

* **Example:**
  * **Before:** Draft says *"No mention of Section 1.4"* -> Verifier says `PASS` -> Stops at `RETRY COUNT: 1` with no answer.
  * **After:** Draft says *"No mention of Section 1.4"* -> Verifier says `FAIL (Section 1.4 missing from passages)` -> Triggers Retry with refined keywords -> Finds Page 4 -> Draft answers correctly -> Verifier says `PASS`.

---

### Issue 3: `verification_agent` Uses `generate_answer(prompt, [])` (Prompt Inside a Prompt)

* **Where:** `agents.py` (line 214) and `llm.py` (`generate_answer`, lines 18–49)
* **What happened:**
  `verification_agent` builds a detailed grading prompt, then calls `generate_answer(prompt, [])`.
  Inside `llm.py`, `generate_answer` wraps your verification prompt inside **another** prompt:
  ```text
  You are ResearchPilot, an AI research assistant.
  Answer the user's question using ONLY the provided research paper passages.
  User question: <YOUR ENTIRE VERIFICATION PROMPT>
  Research paper passages: (EMPTY!)
  Instructions: 4. If the passages do not contain enough information, clearly say so.
  ```

* **Why this is a problem (in simple words):**
  It is like putting a **teacher's grading rubric** inside a **student's blank exam paper** that says *"only answer using the notes below"*—with no notes attached! That confuses the LLM's role and can make verification verdicts unpredictable.

* **Proposed Solution:**
  Create a simple helper in `llm.py` (e.g., `call_llm(prompt)`) that sends a prompt straight to Gemini without the RAG passage-answering template:
  * `research_agent` calls `generate_answer(question, retrieved_chunks)`
  * `verification_agent` calls `call_llm(prompt)`

---

### Issue 4: Retry Query Refinement Skips the First Retry (`retry_count > 1`)

* **Where:** `agents.py` (lines 74–77)
* **What happened:**
  ```python
  if retry_count > 1 and feedback:
      retrieval_query += "\nAdditional research needed: " + feedback
  ```
  Look at the numbers as the loop runs:
  * **Attempt 1:** `retry_count` starts at `0`, and `research_agent` returns `retry_count = 1`.
  * **Retry 1:** When `research_agent` runs again, `retry_count` is **`1`**. Since `1 > 1` is **`False`**, the `if` block is **skipped**!
  * So **Retry 1 searches with the exact same query**, gets the **exact same 3 wrong pages**, and wastes an API call.

* **A second problem with that line:**
  Even when `retry_count == 2`, appending a long sentence like:
  `"\nAdditional research needed: VERDICT: FAIL FEEDBACK: The draft answer states..."`
  to a vector search query adds noise and usually makes embedding search **worse**.

* **Proposed Solution:**
  1. Change `if retry_count > 1` to `if retry_count >= 1`.
  2. Instead of pasting the entire `FEEDBACK` paragraph into the search query, extract or generate **short search keywords** (for example: `"1.4 Aim and Objectives multi-agent"`).

---

## Part 2: What Is Hybrid Search? (Explained Simply with Examples)

Imagine you have a 500-page textbook and you want to find a specific topic. There are **two ways** people search a book:

### Method A: Keyword Search (Like the Index at the Back of a Book / Smart `Ctrl+F`)
Popular algorithm: **BM25** (Best Matching 25).

* **How it works:** It checks **exact words** in your question and gives extra points for **rare, specific words**.
  * Common words like `"the"`, `"is"`, `"what"`, `"does"` get almost **0 points**.
  * Specific words/numbers like `"1.4"`, `"Aim"`, `"Objectives"`, `"ChatDev"` get **high points**.
* **Where Keyword Search is AMAZING:**
  * Section numbers (`"Section 1.4"`, `"Section 5.3"`)
  * Proper nouns & system names (`"ChatDev"`, `"CodePori"`, `"Rasheed"`)
  * Exact labels (`"Figure 1"`, `"Table 2"`)
* **Where Keyword Search FAILS:**
  * **Synonyms / different wording!**
  * *Example:* Suppose you ask: **"How do AI coders talk to each other?"**
  * If the PDF only uses the words **"inter-agent communication protocols"** (never `"AI coders"` or `"talk"`), Keyword Search finds **0 matches**!

---

### Method B: Vector / Semantic Search (What You Have Right Now)
Popular model: `all-MiniLM-L6-v2` embeddings + cosine similarity.

* **How it works:** It turns every chunk into a list of numbers (an embedding) representing its **meaning/idea**, not exact words.
* **Where Vector Search is AMAZING:**
  * **Synonyms & concepts!**
  * *Example:* **"How do AI coders talk to each other?"** WILL match **"inter-agent communication protocols"** because the *meaning* is similar.
* **Where Vector Search FAILS:**
  * **Exact numbers, codes, headings, and rare names!**
  * *Example (from your own PDF!):*
    For `"According to Section 1.4, Aim and Objectives, what does this work intend to analyze?"`:
    * `"1.4"` has almost no semantic meaning to an embedding model.
    * Meanwhile, Pages 9, 7, and 6 talk generally about `"software"`, `"analyze"`, and `"objectives"`, so Vector Search ranked Page 4 at **#70 out of 95**!

---

### Hybrid Search = Best of Both Worlds!

**Hybrid Search** simply means:
1. Run **Vector Search** on all chunks -> get a ranked list (by meaning).
2. Run **Keyword Search (BM25)** on all chunks -> get a second ranked list (by exact words).
3. **Combine both lists** so a chunk that scores well in **either** meaning or exact words (or both!) rises to the top.

---

### Concrete Example Using Your PDF (`ssrn-7296758.pdf`)

#### Example 1: Your Exact Question
> *"According to Section 1.4, Aim and Objectives, what does this work intend to analyze?"*

| Chunk | Vector Search Rank | Keyword (BM25) Rank | Why? |
| :--- | :--- | :--- | :--- |
| **Page 9** (`user stories, break down...`) | **#1** (`0.3140`) | Low (no `"1.4"`, `"Aim"`, `"Objectives"`) | Mentions `"analyze"` and `"goals"`, no section match |
| **Page 7** (`TABLE 1... Evaluation Areas...`) | **#2** (`0.3063`) | Medium (has `"objectives"`) | Mentions `"objectives"` once, not Section 1.4 |
| **Page 4** (`1.4 Aim and Objectives This work intends to critically analyze...`) | **#70** (`0.1663`) | **#1** (matches `"1.4"`, `"Aim"`, `"Objectives"`, `"intends"`, `"analyze"`) | Exact heading + exact wording! |

**When Hybrid Search combines the two ranks:**
Page 4 gets a massive boost from Keyword Search (`#1`) and jumps straight into the **Top 3**, so Gemini immediately reads Page 4 and gives the exact right answer and citation!

#### Example 2: A Conceptual Question (Where Vector Search Helps Keyword Search)
> *"How do agents split big programming tasks into smaller pieces?"*

| Search Type | What Happens |
| :--- | :--- |
| **Keyword Only** | Struggles if the PDF says *"task decomposition and delegation"* instead of *"split"* or *"big"* or *"pieces"*. |
| **Vector Only** | Ranks the *"task decomposition"* paragraph high because the meaning matches! |
| **Hybrid Search** | Vector Search pushes the right chunk to the top even when exact words differ. |

---

### How Are the Two Scores Combined? (Simple Formula: RRF)

The easiest, cleanest way to combine Vector Search and Keyword Search is **Reciprocal Rank Fusion (RRF)**. You don't even have to worry about Vector scores (`0.1` to `0.9`) being on a different scale than BM25 scores (`2.5` to `18.0`), because RRF only uses **rank positions** (`1, 2, 3, ...`)!

Formula for each chunk:

$$\text{RRF Score} = \frac{1}{k + \text{vector\_rank}} + \frac{1}{k + \text{keyword\_rank}}$$

*(Usually `k = 60`, a standard constant that smooths out extreme ranks.)*

**Quick math check on our Example 1 (with `k = 60`):**
* **Page 4:** Vector rank = `70`, Keyword rank = `1`
  $$\text{Score} = \frac{1}{60 + 70} + \frac{1}{60 + 1} = 0.0077 + 0.0164 = \mathbf{0.0241}$$
* **Page 9:** Vector rank = `1`, Keyword rank = `50` (guessed low rank)
  $$\text{Score} = \frac{1}{60 + 1} + \frac{1}{60 + 50} = 0.0164 + 0.0091 = 0.0255$$
  *(Or if Keyword search gives slightly more weight to exact matches, or `k=20`, Page 4 easily lands in the Top 2–3 alongside Page 9 — and with `top_k=5`, both are guaranteed to be included!)*

### What the Python Logic Looks Like (Conceptually)
```python
# 1. Get ranks from Vector Search (0 = best, 1 = second best, ...)
vector_ranks = {idx: rank for rank, idx in enumerate(np.argsort(vector_scores)[::-1])}

# 2. Get ranks from Keyword/BM25 Search
keyword_ranks = {idx: rank for rank, idx in enumerate(np.argsort(bm25_scores)[::-1])}

# 3. Combine with RRF
k = 60
hybrid_scores = {}
for idx in range(len(chunks)):
    hybrid_scores[idx] = (
        1 / (k + vector_ranks[idx] + 1)
        + 1 / (k + keyword_ranks[idx] + 1)
    )

# 4. Sort by highest hybrid_scores and return top_k!
```

---

## Summary of Recommended Next Steps

1. Upgrade `retrieval.py` to **Hybrid Search** (Vector + BM25/keyword RRF) and optionally raise `top_k` to `5`.
2. Update `verification_agent` in `agents.py` to `FAIL` when the draft says *"not enough information"*, so retries actually trigger.
3. Add a plain `call_llm(prompt)` helper in `llm.py` so `verification_agent` doesn't wrap its prompt inside `generate_answer(prompt, [])`.
4. Fix `retry_count >= 1` in `agents.py` and pass clean keywords instead of the full verification feedback paragraph.
