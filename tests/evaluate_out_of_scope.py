
import sys
import pandas as pd
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.retriever import search_faq

# File paths
INPUT_PATH = BASE_DIR / "data" / "out_of_scope_questions.csv"
OUTPUT_PATH = BASE_DIR / "data" / "out_of_scope_results.csv"

# Load questions
df = pd.read_csv(INPUT_PATH)

results = []

print(f"Total questions: {len(df)}")
print("-" * 70)

for _, row in df.iterrows():

    question = row["question"]
    expected_status = row["expected_status"]

    retrieved = search_faq(question, top_k=5)

    if retrieved:
        top_score = retrieved[0]["similarity_score"]
        top_faq_id = retrieved[0]["id"]
        top_faq_question = retrieved[0]["question"]
    else:
        top_score = None
        top_faq_id = None
        top_faq_question = None

    results.append({
        "question": question,
        "expected_status": expected_status,
        "top_score": top_score,
        "top_faq_id": top_faq_id,
        "top_faq_question": top_faq_question
    })

    print(f"\nQuestion: {question}")
    print(f"Expected: {expected_status}")
    print(f"Top similarity: {top_score}")
    print(f"Retrieved FAQ: {top_faq_id} - {top_faq_question}")

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 70)
print("SIMILARITY SCORE ANALYSIS")
print("=" * 70)

print(
    results_df.groupby("expected_status")["top_score"]
    .agg(["count", "min", "median", "max", "mean"])
    .round(4)
)

print("\nDetailed results saved to:")
print(OUTPUT_PATH)
