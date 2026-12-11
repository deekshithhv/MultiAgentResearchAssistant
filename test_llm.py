
from llm import generate_answer

# Sample retrieved passages
retrieved_chunks = [
    {
        "chunk": "Deep learning uses neural networks with multiple layers to learn complex patterns from data.",
        "page": 3
    },
    {
        "chunk": "Neural networks learn by adjusting weights during the training process.",
        "page": 4
    }
]

question = "How does deep learning work?"

answer = generate_answer(question, retrieved_chunks)

print("\nResearchPilot Answer:\n")
print(answer)
