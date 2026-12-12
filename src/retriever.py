
import faiss
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "college_faq.csv"
INDEX_PATH = BASE_DIR / "data" / "faq_index.faiss"

# Load dataset and FAISS index
df = pd.read_csv(DATA_PATH)
index = faiss.read_index(str(INDEX_PATH))

# Load the same embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)



def search_faq(question, top_k=3):

    # Validate student question
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    # Validate top_k
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    top_k = min(top_k, index.ntotal)

    # Convert student question into an embedding
    query_embedding = model.encode(
        [question.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype("float32")

    # Search FAISS index
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "similarity_score": float(score),
            "id": df.iloc[idx]["id"],
            "category": df.iloc[idx]["category"],
            "question": df.iloc[idx]["question"],
            "answer": df.iloc[idx]["answer"]
        })

    return results


if __name__ == "__main__":

    print("Total CSV records:", len(df))
    print("Total FAISS vectors:", index.ntotal)

    # Find FAQ044 in the dataset
    target = df[df["id"] == "FAQ044"]

    print("\nExpected FAQ:")
    print(target[["id", "question", "answer"]].to_string(index=False))

    # Search with the exact FAQ question
    question = "Does attendance affect examination eligibility?"

    results = search_faq(question, top_k=10)

    print("\nRetrieved FAQs:")

    for rank, result in enumerate(results, start=1):
        print("\nRank:", rank)
        print("FAQ ID:", result["id"])
        print("Question:", result["question"])
        print("Similarity:", round(result["similarity_score"], 4))
