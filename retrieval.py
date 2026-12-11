
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def create_embeddings(chunks):
    """Encode chunk dictionaries into normalized embedding vectors."""
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)

    texts = [chunk["text"] for chunk in chunks]

    return model.encode(
        texts,
        normalize_embeddings=True
    )

def search_chunks(question, chunks, embeddings, top_k=3):
    """Return the top_k most similar chunks with page numbers and scores."""
    if not chunks or len(embeddings) == 0 or top_k <= 0:
        return []

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    scores = np.dot(embeddings, question_embedding)
    top_indexes = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indexes:
        results.append({
            "chunk": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results
