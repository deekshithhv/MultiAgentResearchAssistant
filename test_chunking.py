
from chunking import create_chunks

pages = [
    " ".join([f"p1word{i}" for i in range(400)]),
    " ".join([f"p2word{i}" for i in range(100)]),
]

chunks = create_chunks(pages, chunk_size=180, overlap=40)

print("Total chunks:", len(chunks))
print("First chunk page:", chunks[0]["page"])
print("First chunk word count:", len(chunks[0]["text"].split()))
print("Second chunk word count:", len(chunks[1]["text"].split()))
print("First 10 words:", chunks[0]["text"].split()[:10])

assert len(chunks) == 4
assert chunks[0]["page"] == 1
assert len(chunks[0]["text"].split()) == 180
assert chunks[0]["text"].split()[-40:] == chunks[1]["text"].split()[:40]
assert chunks[-1]["page"] == 2
assert len(chunks[-1]["text"].split()) == 100
print("All chunking checks passed!")
