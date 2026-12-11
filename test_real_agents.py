import pymupdf

from chunking import create_chunks
from retrieval import create_embeddings
from agents import build_research_graph


# 1. Enter the path to your test PDF
PDF_PATH = "ssrn-7296758.pdf"


# 2. Extract text from the PDF
with pymupdf.open(PDF_PATH) as document:
    pages = [
        page.get_text()
        for page in document
    ]


# 3. Create chunks and embeddings
chunks = create_chunks(
    pages,
    chunk_size=180,
    overlap=40
)

embeddings = create_embeddings(chunks)


# 4. Enter a question about your PDF
question = "According to Section 1.4, Aim and Objectives, what does this work intend to analyze?"


# 5. Build the LangGraph workflow
graph = build_research_graph()


# 6. Prepare the initial state
initial_state = {
    "question": question,
    "chunks": chunks,
    "embeddings": embeddings,
    "retrieved_chunks": [],
    "draft_answer": "",
    "verification_result": False,
    "feedback": "",
    "final_answer": "",
    "retry_count": 0,
    "max_retries": 2,
    "error": ""
}


# 7. Run the workflow
result = graph.invoke(initial_state)

print("\n========== RETRIEVED PASSAGES ==========\n")

for item in result["retrieved_chunks"]:
    print(f"Page: {item['page']}")
    print(f"Score: {item['score']:.4f}")
    print(item["chunk"])
    print("-" * 60)


# 8. Display the results
print("\n========== FINAL ANSWER ==========\n")
print(result["final_answer"])

print("\n========== VERIFICATION ==========\n")
print(result["verification_result"])

print("\n========== RETRY COUNT ==========\n")
print(result["retry_count"])

if result.get("error"):
    print("\n========== ERROR ==========\n")
    print(result["error"])