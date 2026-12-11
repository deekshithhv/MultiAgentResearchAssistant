
from retrieval import create_embeddings, search_chunks

chunks = [
    {"text": "Machine learning allows computers to learn patterns from data.", "page": 1},
    {"text": "Deep learning uses neural networks with multiple layers.", "page": 2},
    {"text": "Python is a popular programming language.", "page": 3},
    {"text": "The experiment was conducted in Bengaluru.", "page": 4},
]

# Convert the text chunks into embeddings
embeddings = create_embeddings(chunks)

# Ask a question
question = "How do deep learning models work?"

# Find the most relevant chunks
results = search_chunks(
    question,
    chunks,
    embeddings,
    top_k=2
)

print("\nQuestion:", question)
print("\nMost relevant results:")

for result in results:
    print("\nPage:", result["page"], "| Similarity:", round(result["score"], 3))
    print("Text:", result["chunk"])

assert len(results) == 2
assert results[0]["page"] == 2
assert "Deep learning" in results[0]["chunk"]
print("\nAll retrieval checks passed!")
