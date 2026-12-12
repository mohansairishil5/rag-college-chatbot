
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "college_faq.csv"

ORIGINAL_INDEX_PATH = PROJECT_ROOT / "data" / "faq_index.faiss"

EXPERIMENTAL_INDEX_PATH = (
    PROJECT_ROOT / "data" / "faq_index_question_only.faiss"
)


# Load FAQ dataset
df = pd.read_csv(DATA_PATH)


# Load both FAISS indexes
original_index = faiss.read_index(str(ORIGINAL_INDEX_PATH))

experimental_index = faiss.read_index(
    str(EXPERIMENTAL_INDEX_PATH)
)


# Load the same embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Original eight evaluation questions
evaluation_data = [
    {"question": "Does attendance affect examination eligibility?",
     "expected_id": "FAQ044"},

    {"question": "How can I check my attendance?",
     "expected_id": "FAQ040"},

    {"question": "Is attendance compulsory?",
     "expected_id": "FAQ039"},

    {"question": "How do I apply for hostel accommodation?",
     "expected_id": "FAQ047"},

    {"question": "Can attendance records be corrected?",
     "expected_id": "FAQ045"},

    {"question": "Am I allowed to write exams if my attendance is low?",
     "expected_id": "FAQ044"},

    {"question": "Where do I see how many classes I attended?",
     "expected_id": "FAQ040"},

    {"question": "I want to stay in the hostel. What should I do?",
     "expected_id": "FAQ047"}
]


K = 5


def evaluate_index(index, approach_name):

    total_hits = 0
    reciprocal_rank_sum = 0

    print(f"\n========== {approach_name} ==========")

    for item in evaluation_data:

        question = item["question"]
        expected_id = item["expected_id"]

        # Generate query embedding
        query_embedding = model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        # Search the selected FAISS index
        scores, indices = index.search(query_embedding, K)

        retrieved_ids = [
            df.iloc[idx]["id"]
            for idx in indices[0]
            if idx != -1
        ]

        print("\nQuestion:", question)
        print("Expected FAQ:", expected_id)
        print("Retrieved FAQs:", retrieved_ids)

        if expected_id in retrieved_ids:

            total_hits += 1

            rank = retrieved_ids.index(expected_id) + 1

            reciprocal_rank_sum += 1 / rank

            print("Correct FAQ Rank:", rank)

        else:
            print("Correct FAQ: Not found")

    # Calculate metrics
    total_questions = len(evaluation_data)

    hit_at_5 = total_hits / total_questions

    mrr_at_5 = reciprocal_rank_sum / total_questions

    print("\nSuccessful Hits:", total_hits)
    print("Hit@5:", round(hit_at_5, 4))
    print("MRR@5:", round(mrr_at_5, 4))

    return {
        "hits": total_hits,
        "hit_at_5": hit_at_5,
        "mrr_at_5": mrr_at_5
    }


# Evaluate original approach
original_results = evaluate_index(
    original_index,
    "ORIGINAL: CATEGORY + QUESTION + ANSWER"
)


# Evaluate experimental approach
experimental_results = evaluate_index(
    experimental_index,
    "EXPERIMENTAL: CATEGORY + QUESTION"
)


# Final comparison
print("\n========== FINAL COMPARISON ==========")

print(
    f"{'Metric':<15}"
    f"{'Original':<15}"
    f"{'Experimental':<15}"
)

print("-" * 45)

print(
    f"{'Hit@5':<15}"
    f"{original_results['hit_at_5']:<15.4f}"
    f"{experimental_results['hit_at_5']:<15.4f}"
)

print(
    f"{'MRR@5':<15}"
    f"{original_results['mrr_at_5']:<15.4f}"
    f"{experimental_results['mrr_at_5']:<15.4f}"
)

print("\nComparison completed!")
