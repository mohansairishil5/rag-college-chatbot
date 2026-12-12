
import pandas as pd
import sys
from pathlib import Path

# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Add project root to Python's import path
sys.path.insert(0, str(BASE_DIR))

# Import the retriever
from src.retriever import search_faq


# ------------------------------------------
# 1. Project paths
# ------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_PATH = BASE_DIR / "data" / "retrieval_evaluation.csv"
OUTPUT_PATH = BASE_DIR / "data" / "retrieval_threshold_analysis.csv"


# ------------------------------------------
# 2. Load evaluation questions
# ------------------------------------------

df = pd.read_csv(EVALUATION_PATH)

required_columns = {
    "question",
    "expected_id",
    "category",
    "query_type"
}

if not required_columns.issubset(df.columns):
    raise ValueError("Evaluation CSV is missing required columns.")

print("Total evaluation questions:", len(df))


# ------------------------------------------
# 3. Evaluate original retriever
# ------------------------------------------

records = []

for _, row in df.iterrows():

    question = row["question"]
    expected_id = row["expected_id"]

    results = search_faq(question, top_k=5)

    top_score = (
        results[0]["similarity_score"]
        if results else None
    )

    correct_rank = None
    expected_score = None

    for rank, result in enumerate(results, start=1):

        if result["id"] == expected_id:
            correct_rank = rank
            expected_score = result["similarity_score"]
            break

    records.append({
        "question": question,
        "expected_id": expected_id,
        "category": row["category"],
        "query_type": row["query_type"],
        "top_score": top_score,
        "correct_rank": correct_rank,
        "expected_score": expected_score,
        "correct_at_rank_1": correct_rank == 1,
        "correct_in_top_5": correct_rank is not None
    })


# ------------------------------------------
# 4. Save detailed results
# ------------------------------------------

results_df = pd.DataFrame(records)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\nDetailed results saved to:")
print(OUTPUT_PATH)


# ------------------------------------------
# 5. Analyze retrieval confidence
# ------------------------------------------

results_df["retrieval_status"] = results_df[
    "correct_rank"
].apply(
    lambda x:
        "Rank 1" if x == 1
        else "Rank 2-5" if pd.notna(x)
        else "Not in top 5"
)

summary = results_df.groupby(
    "retrieval_status"
)["top_score"].agg(
    ["count", "min", "median", "max", "mean"]
).round(4)

print("\nSimilarity score analysis:")
print(summary.to_string())


# ------------------------------------------
# 6. Analyze by question type
# ------------------------------------------

print("\nRetrieval performance by question type:")

type_summary = results_df.groupby(
    "query_type"
).agg(
    questions=("question", "count"),
    correct_at_rank_1=("correct_at_rank_1", "sum"),
    correct_in_top_5=("correct_in_top_5", "sum"),
    average_top_score=("top_score", "mean")
).round(4)

print(type_summary.to_string())


# ------------------------------------------
# 7. Display weak retrieval cases
# ------------------------------------------

print("\nQuestions where the correct FAQ was not ranked first:")

weak_results = results_df[
    results_df["correct_rank"] != 1
]

print(
    weak_results[
        [
            "question",
            "expected_id",
            "top_score",
            "correct_rank"
        ]
    ].to_string(index=False)
)

print("\nThreshold analysis completed.")
