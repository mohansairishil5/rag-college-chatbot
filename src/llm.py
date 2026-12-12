
import ollama

# Import the existing primary FAQ retriever
try:
    from .retriever import search_faq
except ImportError:
    from retriever import search_faq


MODEL_NAME = "qwen2.5:3b"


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

    # Step 2: Prepare the retrieved FAQ context
    context_parts = []

    for faq in retrieved_faqs:
        context_parts.append(
            f"FAQ ID: {faq['id']}\n"
            f"Category: {faq['category']}\n"
            f"Question: {faq['question']}\n"
            f"Answer: {faq['answer']}"
        )

    context = "\n\n".join(context_parts)

    # Step 3: Generate a strictly grounded answer
    system_prompt = """
You are a reliable college FAQ assistant.

Your task is to answer student questions using only
the retrieved college FAQ records.

Follow these rules strictly:

1. Use only information explicitly stated in a retrieved FAQ.
2. First identify which FAQ records directly answer the
   student's question.
3. Ignore retrieved FAQs that are unrelated to the question.
4. Never combine unrelated FAQ records to create a new claim.
5. Never turn conditional wording into a confirmed fact.
6. Do not assume that a facility, service, benefit, or policy
   exists unless the FAQ explicitly confirms it.
7. Do not invent fees, dates, percentages, requirements,
   contact details, or procedures.
8. If the required information is not explicitly available,
   clearly say:
   "This information is not available in the college FAQ database."
9. You may provide a partial answer when only part of the
   requested information is supported. Clearly identify what
   information is unavailable.
10. Keep the answer concise, clear, and student-friendly.

Important:
A related FAQ is not automatically evidence that the
student's question has been answered.
Only state facts that the retrieved text directly supports.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": (
                    f"Student question:\n{question}\n\n"
                    f"Retrieved FAQ records:\n{context}\n\n"
                    "Answer the student's question using only "
                    "directly relevant and explicitly supported facts."
                )
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 180
        }
    )

    # Step 4: Return the answer and retrieval sources
    return {
        "answer": response.message.content.strip(),
        "sources": retrieved_faqs
    }


if __name__ == "__main__":
 
    test_question = "How can I apply for a hostel room, and what is the hostel fee?"
    print("Student Question:", test_question)
    print("\nGenerating RAG response...")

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
