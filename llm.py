
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Initialize Gemini client
client = genai.Client(api_key=api_key)


def generate_answer(question, retrieved_chunks):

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

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text
