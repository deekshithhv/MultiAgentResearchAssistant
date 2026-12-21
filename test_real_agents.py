"""
Asks several questions to ResearchPilot (full workflow) and prints
the real answers. No expected answers are stored here.

Usage:
    python test_all_questions.py        # ask every question
    python test_all_questions.py 2      # ask only question number 2
"""

import sys

import pymupdf

from chunking import create_chunks
from retrieval import create_embeddings
from agents import build_research_graph


PDF_PATH = "ssrn-7296758.pdf"

QUESTIONS = [
    "Why can adding more agents make the software quality worse instead of better?",
    "How many papers were included in the final systematic review?",
    "What limitations of multi-agent software development does the paper identify?",
]


with pymupdf.open(PDF_PATH) as document:
    pages = [page.get_text() for page in document]

chunks = create_chunks(pages, chunk_size=180, overlap=40)
embeddings = create_embeddings(chunks)
graph = build_research_graph()

selected = [int(a) for a in sys.argv[1:] if a.isdigit()]

for number, question in enumerate(QUESTIONS, start=1):

    if selected and number not in selected:
        continue

    result = graph.invoke({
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
        "error": "",
    })

    print("\n" + "=" * 70)
    print(f"QUESTION {number}: {question}")
    print("=" * 70)
    print("\nRetrieved pages:",
          [item["page"] for item in result.get("retrieved_chunks", [])])
    print("\nANSWER:\n" + result.get("final_answer", ""))
    print("\nVerified:", result.get("verification_result"),
          "| Attempts:", result.get("retry_count"))

    if result.get("error"):
        print("ERROR:", result["error"])
