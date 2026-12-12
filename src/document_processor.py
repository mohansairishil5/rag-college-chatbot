
import pandas as pd
from pathlib import Path

# Locate and load the dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "college_faq.csv"

df = pd.read_csv(DATA_PATH)

# Prepare searchable documents
documents = []

for _, row in df.iterrows():

    document = {
        "id": row["id"],

        "text": (
            f"Category: {row['category']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        ),

        "metadata": {
            "category": row["category"],
            "source": row["source"]
        }
    }

    documents.append(document)


# Display results
print("Document preparation completed!")
print("Total documents:", len(documents))

print("\nFirst prepared document:")
print(documents[0])
