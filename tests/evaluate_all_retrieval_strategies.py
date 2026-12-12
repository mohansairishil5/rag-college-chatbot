
import pandas as pd
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

FAQ_PATH = DATA_DIR / "college_faq.csv"
EVALUATION_PATH = DATA_DIR / "retrieval_evaluation.csv"

ORIGINAL_INDEX_PATH = DATA_DIR / "faq_index.faiss"
QUESTION_ONLY_INDEX_PATH = DATA_DIR / "faq_index_question_only.faiss"
EXPANDED_INDEX_PATH = DATA_DIR / "faq_index_query_expanded.faiss"

MAPPING_PATH = DATA_DIR / "faq_vector_mapping.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


# ==================================================
# 2. LOAD DATA AND MODEL
# ==================================================

print("\nLoading FAQ dataset and evaluation dataset...")

faq_df = pd.read_csv(FAQ_PATH)
evaluation_df = pd.read_csv(EVALUATION_PATH)

required_faq_columns = {
    "id", "question", "answer", "category"
}

required_evaluation_columns = {
    "question", "expected_id", "category", "query_type"
}

if not required_faq_columns.issubset(faq_df.columns):
    raise ValueError("FAQ dataset is missing required columns.")

if not required_evaluation_columns.issubset(evaluation_df.columns):
    raise ValueError("Evaluation dataset is missing required columns.")

if faq_df.empty or evaluation_df.empty:
    raise ValueError("FAQ or evaluation dataset is empty.")

faq_df["id"] = faq_df["id"].astype(str)
evaluation_df["expected_id"] = evaluation_df["expected_id"].astype(str)

if faq_df["id"].duplicated().any():
    raise ValueError("Duplicate FAQ IDs found.")

faq_ids = set(faq_df["id"])

if not set(evaluation_df["expected_id"]).issubset(faq_ids):
    raise ValueError("Evaluation contains unknown FAQ IDs.")

print("FAQ records:", len(faq_df))
print("Evaluation questions:", len(evaluation_df))


# ==================================================
# 3. LOAD EMBEDDING MODEL
# ==================================================

print("\nLoading Sentence Transformer model...")

model = SentenceTransformer(MODEL_NAME)


# ==================================================
# 4. LOAD FAISS INDEXES
# ==================================================

print("\nLoading FAISS indexes...")

original_index = faiss.read_index(
    str(ORIGINAL_INDEX_PATH)
)

question_only_index = faiss.read_index(
    str(QUESTION_ONLY_INDEX_PATH)
)

expanded_index = faiss.read_index(
    str(EXPANDED_INDEX_PATH)
)

mapping_df = pd.read_csv(MAPPING_PATH)

print("Original index vectors:", original_index.ntotal)
print("Question-only vectors:", question_only_index.ntotal)
print("Expanded vectors:", expanded_index.ntotal)


# ==================================================
# 5. VALIDATE INDEXES AND MAPPING
# ==================================================

if original_index.ntotal != len(faq_df):
    raise ValueError("Original index size mismatch.")

if question_only_index.ntotal != len(faq_df):
    raise ValueError("Question-only index size mismatch.")

if expanded_index.ntotal != len(mapping_df):
    raise ValueError("Expanded index and mapping size mismatch.")

required_mapping_columns = {
    "vector_id", "faq_id"
}

if not required_mapping_columns.issubset(mapping_df.columns):
    raise ValueError("Vector mapping is missing required columns.")

mapping_df["faq_id"] = mapping_df["faq_id"].astype(str)

mapping_df = (
    mapping_df.sort_values("vector_id")
    .reset_index(drop=True)
)

if not np.array_equal(
    mapping_df["vector_id"].to_numpy(),
    np.arange(len(mapping_df))
):
    raise ValueError("Vector IDs are not sequential.")

if not set(mapping_df["faq_id"]).issubset(faq_ids):
    raise ValueError("Unknown FAQ ID found in mapping.")

if not (
    original_index.d
    == question_only_index.d
    == expanded_index.d
):
    raise ValueError("Embedding dimensions do not match.")

print("Index and mapping validation successful.")


# ==================================================
# 6. BUILD VECTOR-TO-FAQ MAPPINGS
# ==================================================

faq_id_by_original_vector = faq_df["id"].tolist()

faq_id_by_expanded_vector = (
    mapping_df["faq_id"].tolist()
)


# ==================================================
# 7. RETRIEVAL FUNCTION
# ==================================================

def retrieve_unique_faqs(
    question,
    index,
    vector_to_faq,
    top_k=5
):

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    scores, indices = index.search(
        query_embedding,
        index.ntotal
    )

    results = []
    seen_faq_ids = set()

    for score, vector_id in zip(
        scores[0],
        indices[0]
    ):

        if vector_id < 0:
            continue

        faq_id = str(
            vector_to_faq[int(vector_id)]
        )

        if faq_id in seen_faq_ids:
            continue

        seen_faq_ids.add(faq_id)

        results.append({
            "faq_id": faq_id,
            "similarity": float(score)
        })

        if len(results) == top_k:
            break

    return results


# ==================================================
# 8. DEFINE THREE RETRIEVAL STRATEGIES
# ==================================================

strategies = {

    "Original_Category_Question_Answer": (
        original_index,
        faq_id_by_original_vector
    ),

    "Question_Only": (
        question_only_index,
        faq_id_by_original_vector
    ),

    "Query_Expanded": (
        expanded_index,
        faq_id_by_expanded_vector
    )

}


# ==================================================
# 9. FAQ020 SIMILARITY SCORE DIAGNOSTIC
# ==================================================

diagnostic_question = (
    "Can I split my tuition payment into smaller payments?"
)

print("\n" + "=" * 75)
print("FAQ020 SIMILARITY SCORE DIAGNOSTIC")
print("=" * 75)

for strategy_name, (index, vector_mapping) in strategies.items():

    retrieved = retrieve_unique_faqs(
        diagnostic_question,
        index,
        vector_mapping,
        top_k=TOP_K
    )

    print(f"\nStrategy: {strategy_name}")
    print("-" * 75)

    for rank, item in enumerate(retrieved, start=1):

        faq_id = item["faq_id"]

        faq_row = faq_df.loc[
            faq_df["id"] == faq_id
        ].iloc[0]

        print(
            f"Rank: {rank} | "
            f"FAQ: {faq_id} | "
            f"Similarity: {item['similarity']:.4f}"
        )

        print("Question:", faq_row["question"])


# ==================================================
# 10. EVALUATE ALL BENCHMARK QUESTIONS
# ==================================================

print("\n" + "=" * 75)
print("RUNNING RETRIEVAL EVALUATION")
print("=" * 75)

all_results = []

for row_number, (_, row) in enumerate(
    evaluation_df.iterrows(),
    start=1
):

    question = row["question"]
    expected_id = row["expected_id"]

    for strategy_name, (index, vector_mapping) in strategies.items():

        retrieved = retrieve_unique_faqs(
            question,
            index,
            vector_mapping,
            top_k=TOP_K
        )

        retrieved_ids = [
            item["faq_id"] for item in retrieved
        ]

        rank = (
            retrieved_ids.index(expected_id) + 1
            if expected_id in retrieved_ids
            else None
        )

        reciprocal_rank = (
            1 / rank if rank is not None else 0
        )

        all_results.append({

            "strategy": strategy_name,
            "question": question,
            "expected_id": expected_id,
            "category": row["category"],
            "query_type": row["query_type"],

            "retrieved_ids": ", ".join(retrieved_ids),

            "correct_rank": rank,

            "hit_at_1": int(rank == 1),

            "hit_at_3": int(
                rank is not None and rank <= 3
            ),

            "hit_at_5": int(
                rank is not None and rank <= 5
            ),

            "reciprocal_rank_at_5": reciprocal_rank

        })

    if row_number % 10 == 0:
        print(
            f"Processed {row_number}/"
            f"{len(evaluation_df)} questions."
        )


# ==================================================
# 11. CREATE DETAILED RESULTS
# ==================================================

results_df = pd.DataFrame(all_results)

results_path = (
    DATA_DIR / "all_retrieval_strategies_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ==================================================
# 12. CALCULATE OVERALL METRICS
# ==================================================

summary_df = (
    results_df.groupby("strategy")
    .agg(

        Hit_at_1=("hit_at_1", "mean"),

        Hit_at_3=("hit_at_3", "mean"),

        Hit_at_5=("hit_at_5", "mean"),

        MRR_at_5=("reciprocal_rank_at_5", "mean")

    )
    .reset_index()
)

metric_columns = [
    "Hit_at_1",
    "Hit_at_3",
    "Hit_at_5",
    "MRR_at_5"
]

summary_df[metric_columns] = (
    summary_df[metric_columns] * 100
).round(2)

summary_path = (
    DATA_DIR / "all_retrieval_strategies_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ==================================================
# 13. QUERY-TYPE PERFORMANCE ANALYSIS
# ==================================================

breakdown_df = (
    results_df.groupby(
        ["strategy", "query_type"]
    )
    .agg(

        Hit_at_1=("hit_at_1", "mean"),

        Hit_at_5=("hit_at_5", "mean"),

        MRR_at_5=("reciprocal_rank_at_5", "mean")

    )
    .reset_index()
)

breakdown_df[
    ["Hit_at_1", "Hit_at_5", "MRR_at_5"]
] = (
    breakdown_df[
        ["Hit_at_1", "Hit_at_5", "MRR_at_5"]
    ] * 100
).round(2)

breakdown_path = (
    DATA_DIR / "retrieval_strategy_query_type_breakdown.csv"
)

breakdown_df.to_csv(
    breakdown_path,
    index=False
)


# ==================================================
# 14. DISPLAY FINAL RESULTS
# ==================================================

print("\n" + "=" * 75)
print("OVERALL RETRIEVAL STRATEGY COMPARISON")
print("=" * 75)

print(
    summary_df.to_string(index=False)
)

print("\n" + "=" * 75)
print("PERFORMANCE BY QUERY TYPE")
print("=" * 75)

print(
    breakdown_df.to_string(index=False)
)

print("\n" + "=" * 75)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nFiles saved:")

print(results_path)
print(summary_path)
print(breakdown_path)
