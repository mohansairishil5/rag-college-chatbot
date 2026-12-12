
from pathlib import Path
import sys

# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import search_faq


def test_attendance_retrieval():
    question = "Does attendance affect examination eligibility?"

    results = search_faq(question, top_k=5)

    retrieved_ids = [faq["id"] for faq in results]

    print("\nAttendance Retrieval Results:")
    print(retrieved_ids)

    assert "FAQ044" in retrieved_ids, (
        "Expected FAQ044 in the retrieved results"
    )


def test_attendance_check_retrieval():
    question = "How can I check my attendance?"

    results = search_faq(question, top_k=5)

    retrieved_ids = [faq["id"] for faq in results]

    print("\nAttendance Check Results:")
    print(retrieved_ids)

    assert "FAQ040" in retrieved_ids, (
        "Expected FAQ040 in the retrieved results"
    )


if __name__ == "__main__":
    test_attendance_retrieval()
    test_attendance_check_retrieval()

    print("\nAll retrieval tests passed!")
	