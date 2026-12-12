
import faiss
import numpy as np
import pandas as pd

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

FAQ_PATH = BASE_DIR / "data" / "college_faq.csv"

EMBEDDINGS_PATH = (
    BASE_DIR / "data" / "faq_embeddings_targeted.npy"
)

MAPPING_PATH = (
    BASE_DIR / "data" / "faq_vector_mapping_targeted.csv"
)

INDEX_PATH = (
    BASE_DIR / "data" / "faq_index_targeted.faiss"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

faq_df = pd.read_csv(FAQ_PATH)
embeddings = np.load(EMBEDDINGS_PATH)
mapping_df = pd.read_csv(MAPPING_PATH)

print("FAQs:", len(faq_df))
print("Embeddings:", embeddings.shape)
print("Mapping records:", len(mapping_df))


# ==========================================
# 3. VALIDATE DATA
# ==========================================

if embeddings.ndim != 2:
    raise ValueError("Embeddings must be a 2D array.")

if embeddings.shape[0] != len(mapping_df):
    raise ValueError("Embedding and mapping counts differ.")

if embeddings.shape[1] != 384:
    raise ValueError("Unexpected embedding dimension.")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid values.")

if mapping_df["vector_id"].tolist() != list(range(len(mapping_df))):
    raise ValueError("Vector IDs are not in expected order.")

valid_faq_ids = set(faq_df["id"])

if not set(mapping_df["faq_id"]).issubset(valid_faq_ids):
    raise ValueError("Unknown FAQ ID in mapping.")

if len(embeddings) != 66:
    raise ValueError("Expected exactly 66 vectors.")


# ==========================================
# 4. PREPARE EMBEDDINGS
# ==========================================

embeddings = embeddings.astype("float32")


# ==========================================
# 5. CREATE FAISS INDEX
# ==========================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)


# ==========================================
# 6. SAVE INDEX
# ==========================================

faiss.write_index(index, str(INDEX_PATH))


# ==========================================
# 7. VERIFY INDEX
# ==========================================

loaded_index = faiss.read_index(str(INDEX_PATH))

if loaded_index.ntotal != 66:
    raise ValueError("Saved index does not contain 66 vectors.")

print("\nTargeted FAISS index created successfully!")

print("Total vectors:", loaded_index.ntotal)
print("Vector dimension:", loaded_index.d)
print("Index type:", type(loaded_index).__name__)
print("Index saved at:", INDEX_PATH)
