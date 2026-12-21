from collections import Counter


def create_chunks(pages, chunk_size=180, overlap=40):
    """
    Split a list of page texts into overlapping word chunks with page numbers.

    Words from ALL pages are treated as one continuous stream, so a paragraph
    that runs from the bottom of one page to the top of the next stays in the
    same chunk, and there are no tiny leftover chunks at the end of each page.

    Every word remembers its page. Each chunk stores:
      - "text":       the chunk text
      - "page":       the page that contributes most words to the chunk
                      (this is the page used for citations)
      - "start_page": first page the chunk touches
      - "end_page":   last page the chunk touches
    """
    if isinstance(pages, str):
        raise TypeError("pages must be a list of page strings, not a single str.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size.")

    # One continuous stream of words, each tagged with its page number
    words = []
    word_pages = []

    for page_number, text in enumerate(pages, start=1):
        page_words = text.split()
        words.extend(page_words)
        word_pages.extend([page_number] * len(page_words))

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        pages_in_chunk = word_pages[start:end]
        counts = Counter(pages_in_chunk)

        # Page with the most words; on a tie, the earlier page wins
        main_page = max(counts, key=lambda p: (counts[p], -p))

        chunks.append({
            "text": " ".join(words[start:end]),
            "page": main_page,
            "start_page": pages_in_chunk[0],
            "end_page": pages_in_chunk[-1]
        })

        if end >= len(words):
            break

        start = end - overlap

    return chunks
