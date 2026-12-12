
from retriever import search_faq

question = "If I do not meet the attendance requirements, can I still write my exams?"

results = search_faq(question, top_k=5)

print("\nStudent question:", question)
print("\nRetrieved FAQs:")

for rank, result in enumerate(results, start=1):
    print("\nRank:", rank)
    print("FAQ ID:", result["id"])
    print("Question:", result["question"])
    print("Similarity:", round(result["similarity_score"], 4))
    print("-" * 50)
