
import faiss
import numpy as np
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "college_faq.csv"
EMBEDDINGS_PATH = BASE_DIR / "data" / "faq_embeddings_question_only.npy"
INDEX_PATH = BASE_DIR / "data" / "faq_index_question_only.faiss"

# Load dataset and experimental embeddings
df = pd.read_csv(DATA_PATH)
embeddings = np.load(EMBEDDINGS_PATH)

# Ensure FAISS receives float32 vectors
embeddings = embeddings.astype("float32")

# Get embedding dimension
dimension = embeddings.shape[1]

# Create experimental FAISS index
index = faiss.IndexFlatIP(dimension)

# Add experimental embeddings
index.add(embeddings)

# Save experimental index
faiss.write_index(index, str(INDEX_PATH))

print("Experimental FAISS index created successfully!")
print("Total vectors:", index.ntotal)
print("Vector dimension:", dimension)
print("Index saved at:", INDEX_PATH)
