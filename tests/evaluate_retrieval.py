
from pathlib import Path

import faiss
import pandas as pd

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "college_faq.csv"

EVALUATION_PATH = (
    PROJECT_ROOT / "data" / "retrieval_evaluation.csv"
)

ORIGINAL_INDEX_PATH = (
    PROJECT_ROOT / "data" / "faq_index.faiss"
)

EXPERIMENTAL_INDEX_PATH = (
    PROJECT_ROOT / "data" / "faq_index_question_only.faiss"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

faq_df = pd.read_csv(DATA_PATH)

evaluation_df = pd.read_csv(EVALUATION_PATH)

# Validate evaluation data
required_columns = {
    "question", "expected_id", "category", "query_type"
}

if not required_columns.issubset(evaluation_df.columns):
    raise ValueError("Evaluation CSV is missing required columns.")

# Validate expected FAQ IDs
valid_ids = set(faq_df["id"])

invalid_ids = set(evaluation_df["expected_id"]) - valid_ids

if invalid_ids:
    raise ValueError(f"Invalid expected FAQ IDs: {invalid_ids}")


# ==========================================
# 3. LOAD FAISS INDEXES
# ==========================================

original_index = faiss.read_index(
    str(ORIGINAL_INDEX_PATH)
)

experimental_index = faiss.read_index(
    str(EXPERIMENTAL_INDEX_PATH)
)

# Both indexes must correspond to the original FAQ dataset.
# Their vectors must be stored in the original CSV row order.

for name, index in [
    ("Original", original_index),
    ("Experimental", experimental_index)
]:
    if index.ntotal != len(faq_df):
        raise ValueError(
            f"{name} index has {index.ntotal} vectors, "
            f"but the FAQ dataset has {len(faq_df)} records."
        )

    if index.d != 384:
        raise ValueError(
            f"{name} index has unexpected dimension: {index.d}"
        )


# ==========================================
# 4. LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

TOP_K = 5


def evaluate_index(index, approach_name):

    results = []

    print("\n" + "=" * 75)
    print(f"EVALUATING: {approach_name}")
    print("=" * 75)

    for _, item in evaluation_df.iterrows():

        question = item["question"]
        expected_id = item["expected_id"]

        # Generate query embedding
        query_embedding = model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        # Retrieve top 5 FAQs
        scores, indices = index.search(
            query_embedding,
            TOP_K
        )

        retrieved_ids = [
            faq_df.iloc[idx]["id"]
            for idx in indices[0]
            if idx != -1
        ]

        # Find the correct FAQ rank
        if expected_id in retrieved_ids:
            rank = retrieved_ids.index(expected_id) + 1
        else:
            rank = None

        # Calculate metrics for this question
        hit_at_1 = int(rank == 1)
        hit_at_3 = int(rank is not None and rank <= 3)
        hit_at_5 = int(rank is not None and rank <= 5)

        reciprocal_rank = (
            1 / rank if rank is not None else 0
        )

        results.append({
            "question": question,
            "expected_id": expected_id,
            "category": item["category"],
            "query_type": item["query_type"],
            "retrieved_ids": retrieved_ids,
            "correct_rank": rank,
            "hit_at_1": hit_at_1,
            "hit_at_3": hit_at_3,
            "hit_at_5": hit_at_5,
            "reciprocal_rank": reciprocal_rank
        })

        print(f"\nQuestion: {question}")
        print(f"Expected: {expected_id}")
        print(f"Retrieved: {retrieved_ids}")
        print(f"Correct rank: {rank}")

    results_df = pd.DataFrame(results)

    # Overall metrics
    metrics = {
        "Hit@1": results_df["hit_at_1"].mean(),
        "Hit@3": results_df["hit_at_3"].mean(),
        "Hit@5": results_df["hit_at_5"].mean(),
        "MRR@5": results_df["reciprocal_rank"].mean()
    }

    print("\n---------- OVERALL METRICS ----------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # Category-wise performance
    print("\n---------- CATEGORY PERFORMANCE ----------")

    category_results = results_df.groupby("category")[
        ["hit_at_1", "hit_at_3", "hit_at_5", "reciprocal_rank"]
    ].mean()

    print(category_results.round(4).to_string())

    # Query-type-wise performance
    print("\n---------- QUERY TYPE PERFORMANCE ----------")

    query_results = results_df.groupby("query_type")[
        ["hit_at_1", "hit_at_3", "hit_at_5", "reciprocal_rank"]
    ].mean()

    print(query_results.round(4).to_string())

    # Failed retrievals
    failures = results_df[
        results_df["hit_at_5"] == 0
    ]

    print("\n---------- FAILED RETRIEVALS ----------")

    if failures.empty:
        print("No failed retrievals!")
    else:
        print(
            failures[
                ["question", "expected_id", "retrieved_ids"]
            ].to_string(index=False)
        )

    return metrics, results_df


# ==========================================
# 6. EVALUATE BOTH STRATEGIES
# ==========================================

original_metrics, original_details = evaluate_index(
    original_index,
    "ORIGINAL: CATEGORY + QUESTION + ANSWER"
)

experimental_metrics, experimental_details = evaluate_index(
    experimental_index,
    "EXPERIMENTAL: CATEGORY + QUESTION"
)


# ==========================================
# 7. FINAL COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Original": original_metrics,
    "Question-only": experimental_metrics
})

print("\n" + "=" * 75)
print("FINAL EMBEDDING STRATEGY COMPARISON")
print("=" * 75)

print(comparison.round(4).to_string())


# ==========================================
# 8. SAVE EVALUATION RESULTS
# ==========================================

original_details.to_csv(
    PROJECT_ROOT / "data" / "original_evaluation_results.csv",
    index=False
)

experimental_details.to_csv(
    PROJECT_ROOT / "data" / "question_only_evaluation_results.csv",
    index=False
)

print("\nEvaluation completed successfully!")
print("Detailed results saved in the data folder.")
