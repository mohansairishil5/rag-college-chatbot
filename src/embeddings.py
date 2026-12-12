
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "college_faq.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Convert each FAQ record into searchable text
documents = []

for _, row in df.iterrows():
    text = (
        f"Category: {row['category']}\n"
        f"Question: {row['question']}\n"
        f"Answer: {row['answer']}"
    )
    documents.append(text)

print("Total documents:", len(documents))

# Load pretrained embedding model
model_name = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading embedding model...")
model = SentenceTransformer(model_name)

# Generate embeddings
embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Save embeddings
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_DIR.mkdir(exist_ok=True)

np.save(OUTPUT_DIR / "faq_embeddings.npy", embeddings)

print("\nEmbedding generation completed!")
print("Embedding shape:", embeddings.shape)
print("Embedding data type:", embeddings.dtype)
print("First embedding:")
print(embeddings[0])
