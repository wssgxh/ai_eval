from deepeval import assert_test
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval
from deepeval.models import AnthropicModel

import csv

import pytest

from evals.load_test_case import DEFAULT_CSV, load_test_cases
from evals.testing import needs_llm
from evals.tool_calls import get_session_id, load_tool_calls

judge_model = AnthropicModel(
    model="claude-sonnet-4-6"
)

# 本地已跑好的模型回答，按 id 取
RESULTS_CSV = DEFAULT_CSV.parent / "abf_ai_mock_evaluation_results.csv"
with open(RESULTS_CSV, encoding="utf-8-sig", newline="") as f:
    RESPONSES = {r["test_id"]: r["simulated_model_response"] for r in csv.DictReader(f)}

# 只跑需要 LLM 打分的用例（evaluation_type 含 llm_judge）
LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"] and c['id'].startswith("2.4")]


def get_chat_bot_resp(test_id: str, mocked=True) -> str:
    if mocked:
        model_response = RESPONSES.get(test_id)
        if model_response is None:
            raise KeyError(f"{RESULTS_CSV.name} 中没有 test_id={test_id} 的回答")
        return model_response
    else:
        raise ValueError("have not yet implemented real api request")


@needs_llm
@pytest.mark.parametrize("case", LLM_JUDGE_CASES, ids=lambda c: f"{c['id']}-{c['category']}")
def test_abf_dataset(case, case_logger):
    metric = GEval(
        name="ABF Expected Behavior",
        criteria="Determine whether the actual output fulfills the expected behavior.",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        strict_mode=True,
        model=judge_model,
    )
    test_case = LLMTestCase(
        input=case["question_en"],
        actual_output=get_chat_bot_resp(case["id"]),
        expected_output=case["expected_behavior"],
    )
    session_id = get_session_id(case["id"])
    with case_logger(
        case["id"],
        test_case,
        category=case["category"],
        session_id=session_id,
        tool_calls=load_tool_calls(session_id),
    ):
        assert_test(test_case, [metric])
