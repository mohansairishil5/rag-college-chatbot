
import os
import tomllib
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types
try:
    from .retriever import search_faq
except ImportError:
    from retriever import search_faq


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_NAME = "gemini-3.8-flash"
BASE_DIR = Path(__file__).resolve().parent.parent


# ==================================================
# 2. LOAD GEMINI API KEY
# ==================================================

def get_api_key():

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")

        if api_key:
            return api_key

    except Exception:
        pass

    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        return api_key

    secrets_path = BASE_DIR / ".streamlit" / "secrets.toml"

    if secrets_path.exists():

        with open(secrets_path, "rb") as file:
            secrets = tomllib.load(file)

        api_key = secrets.get("GEMINI_API_KEY")

        if api_key:
            return api_key

    raise ValueError(
        "GEMINI_API_KEY is missing. "
        "Configure it in Streamlit secrets."
    )


# ==================================================
# 3. GENERATE RAG RESPONSE
# ==================================================

def generate_response(question, top_k=3):

    # Step 1: Retrieve relevant FAQs
    retrieved_faqs = search_faq(question, top_k=top_k)

    if not retrieved_faqs:
        return {
            "answer": (
                "I could not find relevant information "
                "in the college FAQ database."
            ),
            "sources": []
        }

    # Step 2: Prepare FAQ context
    context_parts = []

    for faq in retrieved_faqs:

        context_parts.append(
            f"FAQ ID: {faq['id']}\n"
            f"Category: {faq['category']}\n"
            f"Question: {faq['question']}\n"
            f"Answer: {faq['answer']}"
        )

    context = "\n\n".join(context_parts)

    # Step 3: Grounding instructions
    system_prompt = """
You are a reliable college FAQ assistant.

Answer student questions using only the retrieved FAQ records.

Rules:
1. Use only explicitly supported information.
2. Ignore unrelated FAQ records.
3. Never invent fees, dates, policies, or procedures.
4. Do not convert conditional statements into confirmed facts.
5. If only part of the answer is available, answer that part.
6. Clearly state when requested information is unavailable:
   "This information is not available in the college FAQ database."
7. Keep answers concise and student-friendly.
8. Accuracy is more important than completeness.
"""

    # Step 4: Initialize Gemini
    api_key = get_api_key()

    client = genai.Client(api_key=api_key)

    # Step 5: Generate response
    response = client.models.generate_content(
    model=MODEL_NAME,
    contents=(
        f"{system_prompt}\n\n"
        f"STUDENT QUESTION:\n{question}\n\n"
        f"RETRIEVED COLLEGE FAQ RECORDS:\n{context}\n\n"
        "Answer using only directly relevant "
        "and explicitly supported facts."
    ),
    config=types.GenerateContentConfig(
        max_output_tokens=512,
        thinking_config=types.ThinkingConfig(
            thinking_level="LOW"
        )
    )
)

    print("\n========== GEMINI RESPONSE DEBUG ==========")

    print("Raw response:", repr(response.text))

    if response.candidates:

        candidate = response.candidates[0]

        print("Finish reason:", candidate.finish_reason)

        if candidate.content:
            print("Response content:", candidate.content)

    print("Token usage:", response.usage_metadata)

    print("===========================================\n")

    answer = response.text

    if not answer or not answer.strip():

        answer = (
            "I could not generate a response. "
            "Please try asking your question again."
        )

    else:
        answer = answer.strip()

    # Step 8: Return answer and sources
    return {
        "answer": answer,
        "sources": retrieved_faqs
    }


# ==================================================
# 4. STANDALONE TEST
# ==================================================

if __name__ == "__main__":

    test_question = (
        "How can I apply for a hostel room, "
        "and what is the hostel fee?"
    )

    print("Student Question:")
    print(test_question)

    print("\nGenerating RAG response using Gemini...")

    result = generate_response(test_question)

    print("\nAI Answer:")
    print(result["answer"])

    print("\nRetrieved FAQ Sources:")

    for faq in result["sources"]:

        print(
            f"{faq['id']} | "
            f"{faq['question']} | "
            f"Similarity: {faq['similarity_score']:.4f}"
        )
