
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "college_faq.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Create documents using category and question only
documents = []

for _, row in df.iterrows():
    text = (
        f"Category: {row['category']}\n"
        f"Question: {row['question']}"
    )
    documents.append(text)

print("Total documents:", len(documents))

# Load embedding model
model_name = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading embedding model...")
model = SentenceTransformer(model_name)

# Generate normalized embeddings
embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Save experimental embeddings separately
OUTPUT_PATH = BASE_DIR / "data" / "faq_embeddings_question_only.npy"

np.save(OUTPUT_PATH, embeddings)

print("\nExperimental embedding generation completed!")
print("Embedding shape:", embeddings.shape)
print("Embedding data type:", embeddings.dtype)
print("Saved to:", OUTPUT_PATH)
