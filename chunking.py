

def create_chunks(pages, chunk_size=180, overlap=40):
    """Split a list of page texts into overlapping word chunks with page numbers."""
    if isinstance(pages, str):
        raise TypeError("pages must be a list of page strings, not a single str.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size.")

    chunks = []

    for page_number, text in enumerate(pages, start=1):
        words = text.split()
        start = 0

        while start < len(words):
            end = start + chunk_size

            chunks.append({
                "text": " ".join(words[start:end]),
                "page": page_number
            })

            if end >= len(words):
                break

            start = end - overlap

    return chunks
