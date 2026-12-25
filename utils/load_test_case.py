"""Load the AXF AI evaluation dataset CSV."""
import csv
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "axf_ai_llm_eval_dataset.csv"
FIELDS = ("id", "category", "question_en", "expected_behavior", "evaluation_type")


def load_test_cases(path: str | Path = DEFAULT_CSV) -> list[dict[str, str]]:
    """Return [{"id", "category", "question_en", "expected_behavior", "evaluation_type"}, ...]."""
    # utf-8-sig strips the BOM added by Excel exports; otherwise the first column becomes "\ufeffid"
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: row[k].strip() for k in FIELDS} for row in csv.DictReader(f)]


if __name__ == "__main__":
    LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"] and c['id'] == "1.1"]

    print(LLM_JUDGE_CASES)