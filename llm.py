import os
import time
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.8-flash"


# Temporary Gemini errors worth retrying (overloaded server, rate limit).
RETRYABLE_ERRORS = (
    "503", "429", "unavailable", "resource_exhausted",
    "high demand", "overloaded", "timed out",
)
MAX_API_ATTEMPTS = 4


def call_llm(prompt):
    """
    Send a plain prompt to Gemini and return the text (no RAG template).

    Temporary errors (503 overloaded, 429 rate limit) are retried with
    exponential backoff: wait 2s, 4s, 8s. Other errors are raised at once.
    """
    delay = 2

    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            return response.text or ""

        except Exception as error:
            message = str(error).lower()
            is_temporary = any(word in message for word in RETRYABLE_ERRORS)

            if not is_temporary or attempt == MAX_API_ATTEMPTS:
                raise

            print(f"[llm] Gemini temporarily unavailable "
                  f"(attempt {attempt}/{MAX_API_ATTEMPTS}). "
                  f"Retrying in {delay}s...")
            time.sleep(delay)
            delay *= 2


def generate_answer(question, retrieved_chunks):
    """Answer a question using ONLY the retrieved research paper passages."""

    context = ""

    for i, item in enumerate(retrieved_chunks, start=1):
        context += (
            f"\nPassage {i} (Page {item['page']}):\n"
            f"{item['chunk']}\n"
        )

    prompt = f"""
You are ResearchPilot, an AI research assistant.

Answer the user's question using ONLY the provided research paper passages.

User question:
{question}

Research paper passages:
{context}

Instructions:
1. Answer clearly and accurately.
2. Do not invent information.
3. Include page-number citations for supporting claims.
4. If the passages do not contain enough information, clearly say so.
"""

    return call_llm(prompt)
