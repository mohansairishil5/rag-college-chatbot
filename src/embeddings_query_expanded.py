
import pandas as pd
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

FAQ_PATH = BASE_DIR / "data" / "college_faq.csv"

VARIATIONS_PATH = (
    BASE_DIR / "data" / "targeted_query_variations.csv"
)

OUTPUT_EMBEDDINGS = (
    BASE_DIR / "data" / "faq_embeddings_targeted.npy"
)

OUTPUT_MAPPING = (
    BASE_DIR / "data" / "faq_vector_mapping_targeted.csv"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

faq_df = pd.read_csv(FAQ_PATH)
variations_df = pd.read_csv(VARIATIONS_PATH)

print("Original FAQs:", len(faq_df))
print("Targeted variations:", len(variations_df))


# ==========================================
# 3. VALIDATE DATA
# ==========================================

required_columns = {"faq_id", "variation"}

if not required_columns.issubset(variations_df.columns):
    raise ValueError("Targeted variations CSV has missing columns.")

if faq_df["id"].duplicated().any():
    raise ValueError("Duplicate FAQ IDs found.")

if variations_df[["faq_id", "variation"]].isna().any().any():
    raise ValueError("Missing FAQ IDs or variations.")

if variations_df["faq_id"].isin(faq_df["id"]).all() is False:
    raise ValueError("Unknown FAQ ID found in variations.")

if variations_df["variation"].astype(str).str.strip().eq("").any():
    raise ValueError("Empty variation found.")

if len(variations_df) != 6:
    raise ValueError("Expected exactly six targeted variations.")

if set(variations_df["faq_id"]) != {"FAQ036", "FAQ059"}:
    raise ValueError("Expected variations for FAQ036 and FAQ059 only.")

if variations_df["variation"].duplicated().any():
    raise ValueError("Duplicate variations found.")


# ==========================================
# 4. PREPARE ORIGINAL FAQ DOCUMENTS
# ==========================================

documents = []
mapping_records = []

for _, row in faq_df.iterrows():

    text = (
        f"Category: {row['category']}\n"
        f"Question: {row['question']}"
    )

    documents.append(text)

    mapping_records.append({
        "vector_id": len(mapping_records),
        "faq_id": row["id"],
        "category": row["category"],
        "text_type": "original",
        "searchable_text": text
    })


# ==========================================
# 5. ADD TARGETED VARIATIONS
# ==========================================

for _, row in variations_df.iterrows():

    faq_id = row["faq_id"]

    faq_record = faq_df.loc[
        faq_df["id"] == faq_id
    ].iloc[0]

    category = faq_record["category"]

    text = (
        f"Category: {category}\n"
        f"Question: {row['variation']}"
    )

    documents.append(text)

    mapping_records.append({
        "vector_id": len(mapping_records),
        "faq_id": faq_id,
        "category": category,
        "text_type": "targeted_variation",
        "searchable_text": text
    })


# ==========================================
# 6. CREATE VECTOR MAPPING
# ==========================================

mapping_df = pd.DataFrame(mapping_records)

if len(documents) != len(mapping_df):
    raise ValueError("Document and mapping counts differ.")

print("\nOriginal vectors:", len(faq_df))
print("Targeted vectors:", len(variations_df))
print("Total searchable vectors:", len(documents))


# ==========================================
# 7. LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 8. GENERATE EMBEDDINGS
# ==========================================

embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
).astype("float32")


# ==========================================
# 9. SAVE OUTPUTS
# ==========================================

np.save(OUTPUT_EMBEDDINGS, embeddings)

mapping_df.to_csv(
    OUTPUT_MAPPING,
    index=False
)


# ==========================================
# 10. VALIDATE OUTPUTS
# ==========================================

if embeddings.shape != (66, 384):
    raise ValueError(
        f"Unexpected embedding shape: {embeddings.shape}"
    )

if len(mapping_df) != 66:
    raise ValueError("Expected 66 mapping records.")

print("\nTargeted embedding generation completed!")

print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)
print("Mapping records:", len(mapping_df))

print("\nSaved embeddings:", OUTPUT_EMBEDDINGS)
print("Saved mapping:", OUTPUT_MAPPING)

print("\nVariation mapping:")
print(
    mapping_df[mapping_df["text_type"] == "targeted_variation"]
    .to_string(index=False)
)
