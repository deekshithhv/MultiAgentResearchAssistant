import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Very common words add noise to keyword (BM25) matching, so we drop them.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "this", "that", "these",
    "those", "it", "its", "as", "at", "by", "from", "what", "which",
    "who", "whom", "does", "do", "did", "how", "why", "when", "where",
    "according", "about", "can", "could", "would", "should", "please",
}

# Added to a chunk's fused score when the question names its page
# (e.g. "what is on page 4?"). Larger than the max RRF score (~0.033),
# so the named page always wins.
PAGE_BOOST = 0.05

# Added when the question names a section number (e.g. "Section 1.4") and a
# chunk contains that exact number. A named section is a precise reference,
# so it should beat the fuzzy semantic ranking. Larger than the biggest
# possible score from the two rankings alone (2 / 61 = ~0.033).
SECTION_BOOST = 0.04


def create_embeddings(chunks):
    """Encode chunk dictionaries into normalized embedding vectors."""
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)

    texts = [chunk["text"] for chunk in chunks]

    return model.encode(
        texts,
        normalize_embeddings=True
    )


def _vector_scores(question, embeddings):
    """Cosine similarity between the question and every chunk."""
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )
    return np.dot(embeddings, question_embedding)


def search_chunks(question, chunks, embeddings, top_k=3):
    """Vector-only search: top_k most similar chunks with page and score."""
    if not chunks or len(embeddings) == 0 or top_k <= 0:
        return []

    scores = _vector_scores(question, embeddings)
    top_indexes = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indexes:
        results.append({
            "chunk": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results


def _stem(word):
    """Very light stemming: 'objectives' -> 'objective' (plural -s only)."""
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokenize(text):
    """
    Lowercase tokens without stopwords.
    Section numbers stay whole ('1.4' -> '1.4', not '1' and '4').
    """
    tokens = re.findall(r"\d+(?:\.\d+)*|[a-z]+", text.lower())
    return [_stem(token) for token in tokens if token not in STOPWORDS]


def _sections_mentioned(question):
    """Section numbers named in the question, e.g. 'Section 1.4' -> {'1.4'}."""
    return set(re.findall(r"\bsections?\s+(\d+(?:\.\d+)*)", question.lower()))


def _pages_mentioned(question):
    """Page numbers named in the question, e.g. 'page 4' -> {4}."""
    return {int(n) for n in re.findall(r"\bpages?\s+(\d+)\b", question.lower())}


def hybrid_search_chunks(question, chunks, embeddings, top_k=5, rrf_k=60):
    """
    Hybrid search = semantic (embeddings) + keyword (BM25), merged with
    Reciprocal Rank Fusion (RRF).

    Each chunk gets 1 / (rrf_k + rank) from every ranking it appears in,
    and the scores are added up. Chunks ranked high by BOTH methods rise
    to the top, and we never have to normalise two different score scales.

    Returns dicts with: chunk, page, score (fused), vector_score, keyword_score.
    """
    if not chunks or len(embeddings) == 0 or top_k <= 0:
        return []

    # 1. Semantic ranking (understands meaning)
    vector_scores = _vector_scores(question, embeddings)
    vector_order = np.argsort(vector_scores)[::-1]

    # 2. Keyword ranking (matches exact words like "Section 1.4")
    chunk_tokens = [_tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(chunk_tokens)
    keyword_scores = np.asarray(bm25.get_scores(_tokenize(question)))
    # Only chunks that actually share a keyword take part in this ranking.
    keyword_order = [
        i for i in np.argsort(keyword_scores)[::-1] if keyword_scores[i] > 0
    ]

    # 3. Reciprocal Rank Fusion
    fused = np.zeros(len(chunks))

    for rank, index in enumerate(vector_order):
        fused[index] += 1.0 / (rrf_k + rank + 1)

    for rank, index in enumerate(keyword_order):
        fused[index] += 1.0 / (rrf_k + rank + 1)

    # 4. Direct page requests ("what is on page 4?")
    pages = _pages_mentioned(question)
    if pages:
        for index, chunk in enumerate(chunks):
            if chunk["page"] in pages:
                fused[index] += PAGE_BOOST

    # 5. Direct section requests ("According to Section 1.4 ...")
    sections = _sections_mentioned(question)
    if sections:
        for index, tokens in enumerate(chunk_tokens):
            if sections & set(tokens):
                fused[index] += SECTION_BOOST

    top_indexes = np.argsort(fused)[::-1][:top_k]

    results = []

    for index in top_indexes:
        results.append({
            "chunk": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(fused[index]),
            "vector_score": float(vector_scores[index]),
            "keyword_score": float(keyword_scores[index])
        })

    return results
