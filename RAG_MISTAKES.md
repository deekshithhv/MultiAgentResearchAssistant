# Mistakes Made in ResearchPilot (And How to Avoid Them Next Time)

This guide explains every bug that broke **ResearchPilot**, **why** it happened, and **how** to avoid repeating it in future RAG (Retrieval-Augmented Generation) projects.

---

## Mistake 1: Passing a `str` (Single Text) Instead of a `list[str]` (List of Pages)

### What happened
In `app.py`, you extracted a list of pages:
```python
pages = [page.get_text() for page in document]
full_text = "\n".join(pages)
chunks = create_chunks(full_text, ...)
```
Meanwhile, `create_chunks(pages, ...)` in `chunking.py` was written to expect a **list of pages**:
```python
for page_number, text in enumerate(pages, start=1):
    words = text.split()
```

### Why it broke the app
In Python, both a `list` and a `str` can be looped over with `for ... in ...`:
- Looping over a `list` gives you **one page at a time**.
- Looping over a `str` gives you **one character at a time** (`"H"`, `"e"`, `"l"`, `"l"`, `"o"`).

So Python did not raise an error! Instead, it quietly turned **every single letter** in the PDF into its own tiny chunk, labeled with the character number as the "Page number" (e.g., `Page 4512`), and made the embedding model process tens of thousands of single letters.

### How to fix it
1. Pass `pages` directly to `create_chunks(pages, ...)`.
2. Add a guard inside `create_chunks`:
   ```python
   if isinstance(pages, str):
       raise TypeError("pages must be a list of page strings, not a single str.")
   ```
   **Lesson:** Whenever a function expects a list of strings, check `isinstance(x, str)` so Python fails loudly instead of looping letter-by-letter.

---

## Mistake 2: Changing a Data Format in One File Without Updating All Callers & Tests

### What happened
Originally, your chunks were plain strings:
```python
["first chunk text", "second chunk text"]
```
Later, you upgraded `chunking.py` and `retrieval.py` to include page numbers using dictionaries:
```python
[
    {"text": "first chunk text", "page": 1},
    {"text": "second chunk text", "page": 1},
]
```
However, `test_chunking.py` and `test_retrieval.py` were never updated:
- `test_chunking.py` called `chunks[0].split()` -> crashed with `AttributeError: 'dict' object has no attribute 'split'`.
- `test_retrieval.py` passed strings to `create_embeddings(chunks)` -> crashed with `TypeError: string indices must be integers, not 'str'`.

### Why it matters
Think of the return value of a function as a **contract** between files. If `chunking.py` changes what it returns (from `str` to `dict`), every file that touches it (`app.py`, `retrieval.py`, and all test files) must follow the new contract.

### How to fix it
Whenever you change a function's input or output shape:
1. Search your whole project for every place that calls that function.
2. Update your test files **at the same time**, and run them right after the edit.

---

## Mistake 3: Making Chunks Bigger Than the Embedding Model's Limit

### What happened
You used `chunk_size=1000` (1,000 **words**) with `sentence-transformers/all-MiniLM-L6-v2`.

### Why it hurts RAG quality
Embedding models have a maximum input size measured in **tokens** (roughly 0.75 words per token):
- `all-MiniLM-L6-v2` only reads up to **256 tokens** (about **180–200 words**).
- If you feed it a 1,000-word chunk, it **silently cuts off** the remaining ~800 words!
- That means if the answer to a user's question is in the middle or end of a 1,000-word chunk, the search will never find it.

### How to fix it
Match your chunk size to your embedding model's limit:
- For `all-MiniLM-L6-v2`, use around **`chunk_size=180` words** with **`overlap=40` words**.
- **Rule of thumb:** Always check your embedding model's `max_seq_length` before picking `chunk_size`.

---

## Mistake 4: Recomputing Everything on Every Streamlit Click

### What happened
In `app.py`, PDF reading, chunking, and `create_embeddings(chunks)` ran directly inside the main script without caching.

### Why it hurts performance
**Streamlit re-runs your entire Python file from top to bottom every single time you type in a text box or click a button.**
Without caching, clicking **"Find Relevant Passages"** makes your app:
1. Re-open and re-read the PDF.
2. Re-split all pages into chunks.
3. Re-compute all embeddings from scratch—even though the PDF didn't change!

### How to fix it
Wrap heavy, unchanging work (PDF parsing + chunking + embedding) in `@st.cache_data`:
```python
@st.cache_data(show_spinner=False)
def process_pdf(pdf_bytes):
    ...
```
Now Streamlit runs it **once per uploaded PDF** and reuses the result instantly when you ask questions.

---

## Mistake 5: Missing Guardrails for Edge Cases

### What happened
- If `overlap >= chunk_size` was ever passed to `create_chunks`, the `while` loop would move backward or stay in place forever (infinite loop).
- If `chunks` was empty `[]`, `np.dot(embeddings, question_embedding)` in `retrieval.py` could crash on empty array shapes.

### How to fix it
Always validate bad inputs at the top of your functions:
- Check `chunk_size > 0` and `0 <= overlap < chunk_size`.
- Return early (`[]` or empty array) if `chunks` is empty.

---

## Mistake 6: `GEMINI_API_KEY not found in .env file` (`test_gemini.py`)

### What happened
When running `python test_gemini.py`, Python threw:
```text
ValueError: GEMINI_API_KEY not found in .env file
```
because `os.getenv("GEMINI_API_KEY")` returned `None` or an empty string `""` after `load_dotenv()`.

### Why this happens (common fresher pitfalls)
1. **Unsaved or empty `.env` file:** If you edited `.env` in your IDE/editor and forgot to press `Ctrl+S` before running `python test_gemini.py`, Python reads the old empty file on disk.
2. **Wrong file name or folder (especially on Windows):**
   - Creating `.env.txt` by mistake (when Windows hides file extensions).
   - Running `python` from a different directory than the one containing `.env`.
3. **Wrong file encoding (UTF-16):** Creating `.env` in PowerShell with `echo ... > .env` saves it as UTF-16, which `python-dotenv` cannot read properly. Always save `.env` as **UTF-8**.
4. **Wrong variable name or stale terminal variable:**
   - The key name in `.env` (`GEMINI_API_KEY=...`) must match `os.getenv("GEMINI_API_KEY")` character-for-character.
   - If `GEMINI_API_KEY=""` is already set in your terminal, `load_dotenv()` will not overwrite it unless you pass `load_dotenv(override=True)`.

### How to fix it
1. Make sure `.env` is saved (`Ctrl+S`) in the project root as UTF-8 with:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```
2. Keep `.env` listed in `.gitignore` (which you already did!) so you never push your secret key to GitHub.
3. For extra reliability in Python, load the `.env` next to the script:
   ```python
   from pathlib import Path
   from dotenv import load_dotenv

   load_dotenv(Path(__file__).with_name(".env"), override=True)
   ```

---

## Quick RAG Checklist for Your Next Project

1. **Know your data shapes:** Write down what each step outputs (`pages: list[str]`, `chunks: list[dict]`, `embeddings: np.ndarray`).
2. **Never loop over a string by mistake:** Guard functions expecting lists with `isinstance(x, str)`.
3. **Fit the model window:** Keep `chunk_size` smaller than your embedding model's token limit.
4. **Cache heavy steps in Streamlit:** Put PDF parsing and embedding creation inside `@st.cache_data`.
5. **Run your tests after every change:** Don't leave test scripts behind when you change how chunks look.
6. **Check your `.env` setup:** Confirm `.env` is saved (UTF-8), in `.gitignore`, and uses the exact variable name your code reads.
