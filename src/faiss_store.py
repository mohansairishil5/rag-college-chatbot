
import faiss
import numpy as np
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "college_faq.csv"
EMBEDDINGS_PATH = BASE_DIR / "data" / "faq_embeddings.npy"
INDEX_PATH = BASE_DIR / "data" / "faq_index.faiss"

# Load dataset and embeddings
df = pd.read_csv(DATA_PATH)
embeddings = np.load(EMBEDDINGS_PATH)

# Ensure FAISS receives float32 vectors
embeddings = embeddings.astype("float32")

# Get embedding dimension
dimension = embeddings.shape[1]

# Create FAISS index
index = faiss.IndexFlatIP(dimension)

# Add embeddings to index
index.add(embeddings)

# Save the index
faiss.write_index(index, str(INDEX_PATH))

print("FAISS index created successfully!")
print("Total vectors:", index.ntotal)
print("Vector dimension:", dimension)
print("Index saved at:", INDEX_PATH)
