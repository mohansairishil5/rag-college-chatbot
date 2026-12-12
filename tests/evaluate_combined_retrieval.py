
import sys
import pandas as pd

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS AND IMPORTS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from src.retriever import search_faq as original_search
from src.retriever_query_expanded import search_faq as targeted_search


RETRIEVAL_PATH = BASE_DIR / "data" / "retrieval_evaluation.csv"
SCOPE_PATH = BASE_DIR / "data" / "out_of_scope_questions.csv"

OUTPUT_PATH = (
    BASE_DIR / "data" / "targeted_vs_original_comparison.csv"
)


# ==========================================
# 2. LOAD EVALUATION DATA
# ==========================================

retrieval_df = pd.read_csv(RETRIEVAL_PATH)
scope_df = pd.read_csv(SCOPE_PATH)

retrieval_df["expected_status"] = "answerable"

columns = ["question", "expected_status", "expected_id"]

retrieval_df = retrieval_df[columns]
scope_df = scope_df[columns]

combined_df = pd.concat(
    [retrieval_df, scope_df],
    ignore_index=True
)

print("Total evaluation questions:", len(combined_df))
print("=" * 75)


# ==========================================
# 3. EVALUATE ONE RETRIEVER
# ==========================================

def evaluate_retriever(question, expected_id, search_function):

    retrieved = search_function(question, top_k=5)

    if not retrieved:
        return {
            "top_score": None,
            "top_faq_id": None,
            "top_faq_question": None,
            "correct_rank": None,
            "matched_type": None,
            "reciprocal_rank": 0.0
        }

    top_result = retrieved[0]

    correct_rank = None

    if pd.notna(expected_id):

        for rank, item in enumerate(retrieved, start=1):

            if item["id"] == expected_id:
                correct_rank = rank
                break

    reciprocal_rank = (
        1 / correct_rank
        if correct_rank is not None
        else 0.0
    )

    return {
        "top_score": top_result["similarity_score"],
        "top_faq_id": top_result["id"],
        "top_faq_question": top_result["question"],
        "correct_rank": correct_rank,
        "matched_type": top_result.get("matched_type", "original"),
        "reciprocal_rank": reciprocal_rank
    }


# ==========================================
# 4. RUN BOTH RETRIEVERS
# ==========================================

results = []

for position, row in combined_df.iterrows():

    question = row["question"]
    expected_id = row["expected_id"]
    expected_status = row["expected_status"]

    original = evaluate_retriever(
        question,
        expected_id,
        original_search
    )

    targeted = evaluate_retriever(
        question,
        expected_id,
        targeted_search
    )

    result = {
        "question": question,
        "expected_status": expected_status,
        "expected_id": expected_id
    }

    for key, value in original.items():
        result[f"original_{key}"] = value

    for key, value in targeted.items():
        result[f"targeted_{key}"] = value

    results.append(result)

    print(f"\nQuestion {position + 1}: {question}")
    print("Expected FAQ:", expected_id)

    print(
        "Original:",
        original["top_faq_id"],
        "| Rank:",
        original["correct_rank"],
        "| Score:",
        round(original["top_score"], 4)
        if original["top_score"] is not None else None
    )

    print(
        "Targeted:",
        targeted["top_faq_id"],
        "| Rank:",
        targeted["correct_rank"],
        "| Score:",
        round(targeted["top_score"], 4)
        if targeted["top_score"] is not None else None,
        "| Match:",
        targeted["matched_type"]
    )


# ==========================================
# 5. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

answerable = results_df[
    results_df["expected_status"] == "answerable"
]

unanswerable = results_df[
    results_df["expected_status"] == "unanswerable"
]


def print_metrics(strategy):

    ranks = answerable[f"{strategy}_correct_rank"]

    hit_at_1 = ranks.eq(1).mean() * 100
    hit_at_5 = ranks.notna().mean() * 100

    mrr_at_5 = (
        answerable[f"{strategy}_reciprocal_rank"].mean() * 100
    )

    print(f"\n{strategy.upper()} RETRIEVAL PERFORMANCE")
    print("-" * 50)

    print(f"Hit@1: {hit_at_1:.2f}%")
    print(f"Hit@5: {hit_at_5:.2f}%")
    print(f"MRR@5: {mrr_at_5:.2f}%")


print("\n" + "=" * 75)
print("FINAL COMPARISON")
print("=" * 75)

print("Total questions:", len(results_df))
print("Answerable:", len(answerable))
print("Unanswerable:", len(unanswerable))

print_metrics("original")
print_metrics("targeted")


# ==========================================
# 7. OUT-OF-SCOPE SCORE COMPARISON
# ==========================================

print("\nUNANSWERABLE QUESTION SCORE DISTRIBUTION")
print("-" * 60)

for strategy in ["original", "targeted"]:

    print(f"\n{strategy.upper()}")

    print(
        unanswerable[f"{strategy}_top_score"]
        .agg(["count", "min", "median", "max", "mean"])
        .round(4)
    )


# ==========================================
# 8. RETRIEVAL FAILURES
# ==========================================

print("\nANSWERABLE QUESTIONS MISSED BY EACH STRATEGY")
print("-" * 60)

for strategy in ["original", "targeted"]:

    failures = answerable[
        answerable[f"{strategy}_correct_rank"].isna()
    ]

    print(f"\n{strategy.upper()} failures:")

    print(
        failures[
            [
                "question",
                "expected_id",
                f"{strategy}_top_faq_id",
                f"{strategy}_top_score"
            ]
        ].to_string(index=False)
    )


# ==========================================
# 9. SAVE LOCATION
# ==========================================

print("\nComparison completed successfully!")

print("Results saved to:")
print(OUTPUT_PATH)
