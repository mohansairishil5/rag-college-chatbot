
import faiss
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "college_faq.csv"

INDEX_PATH = BASE_DIR / "data" / "faq_index_targeted.faiss"

MAPPING_PATH = BASE_DIR / "data" / "faq_vector_mapping_targeted.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

faq_df = pd.read_csv(DATA_PATH)
mapping_df = pd.read_csv(MAPPING_PATH)

index = faiss.read_index(str(INDEX_PATH))


# ==========================================
# 3. VALIDATE MAPPING
# ==========================================

if index.ntotal != len(mapping_df):
    raise ValueError("FAISS index and mapping counts differ.")

if mapping_df["vector_id"].tolist() != list(range(len(mapping_df))):
    raise ValueError("Vector mapping order is invalid.")

if mapping_df["faq_id"].isna().any():
    raise ValueError("Missing FAQ IDs in mapping.")

if not set(mapping_df["faq_id"]).issubset(set(faq_df["id"])):
    raise ValueError("Unknown FAQ ID in mapping.")

if index.d != 384:
    raise ValueError("Unexpected FAISS index dimension.")


# ==========================================
# 4. CREATE LOOKUPS
# ==========================================

vector_to_faq = (
    mapping_df.set_index("vector_id")["faq_id"].to_dict()
)

faq_lookup = faq_df.set_index("id").to_dict("index")


# ==========================================
# 5. LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 6. RETRIEVAL FUNCTION
# ==========================================

def search_faq(question, top_k=5):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # Search more vectors because multiple vectors
    # may map to the same original FAQ.
    search_k = min(index.ntotal, max(top_k * 5, top_k))

    scores, indices = index.search(
        query_embedding,
        search_k
    )

    results = []
    seen_faq_ids = set()

    for score, vector_id in zip(scores[0], indices[0]):

        if vector_id == -1:
            continue

        vector_id = int(vector_id)
        faq_id = vector_to_faq[vector_id]

        if faq_id in seen_faq_ids:
            continue

        seen_faq_ids.add(faq_id)

        faq = faq_lookup[faq_id]
        matched_vector = mapping_df.iloc[vector_id]

        results.append({
            "similarity_score": float(score),
            "id": faq_id,
            "category": faq["category"],
            "question": faq["question"],
            "answer": faq["answer"],
            "matched_text": matched_vector["searchable_text"],
            "matched_type": matched_vector["text_type"]
        })

        if len(results) == top_k:
            break

    return results


# ==========================================
# 7. TEST RETRIEVAL
# ==========================================

if __name__ == "__main__":

    print("Total original FAQs:", len(faq_df))
    print("Total FAISS vectors:", index.ntotal)

    test_questions = [
        "How can I get my exam paper checked again?",
        "How do I request a review of my examination marks?",
        "Where can I find information about company recruitment visits?",
        "How are students informed about campus hiring events?"
    ]

    for question in test_questions:

        print("\n" + "=" * 65)
        print("Student question:", question)

        results = search_faq(question, top_k=5)

        for rank, result in enumerate(results, start=1):

            print("\nRank:", rank)
            print("FAQ ID:", result["id"])
            print("Original question:", result["question"])
            print("Matched type:", result["matched_type"])
            print("Matched text:", result["matched_text"])
            print(
                "Similarity:",
                round(result["similarity_score"], 4)
            )
