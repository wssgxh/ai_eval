"""读取 ABF AI 评估数据集 CSV。"""
import csv
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent / "data" / "abf_ai_llm_eval_dataset.csv"
FIELDS = ("id", "category", "question_en", "expected_behavior", "evaluation_type")


def load_test_cases(path: str | Path = DEFAULT_CSV) -> list[dict[str, str]]:
    """返回 [{"id", "category", "question_en", "expected_behavior", "evaluation_type"}, ...]"""
    # utf-8-sig：去掉 Excel 导出带的 BOM，否则第一列名会变成 "\ufeffid"
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: row[k].strip() for k in FIELDS} for row in csv.DictReader(f)]


if __name__ == "__main__":
    RESULTS_CSV = DEFAULT_CSV.parent / "abf_ai_mock_evaluation_results.csv"
    with open(RESULTS_CSV, encoding="utf-8-sig", newline="") as f:
        RESPONSES = {r["test_id"]: r["simulated_model_response"] for r in csv.DictReader(f)}

    LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"] and c['id'] == "1.1"]

    print(LLM_JUDGE_CASES)