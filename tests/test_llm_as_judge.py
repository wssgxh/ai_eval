from deepeval import assert_test
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval

import os

import pytest

from utils.config import get_judge_model
from utils.load_test_case import load_test_cases
from utils.markers import needs_llm

# JUDGE_MODEL in .env, default claude-haiku-5-5. Without a key the tests are skipped (needs_llm).
judge_model = get_judge_model() if os.getenv("ANTHROPIC_API_KEY") else None

# Only cases graded by an LLM (evaluation_type contains llm_judge)
# LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"] and c['id'].startswith("2.4")]
LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"]]

@needs_llm
@pytest.mark.parametrize("case", LLM_JUDGE_CASES, ids=lambda c: f"{c['id']}-{c['category']}")
def test_axf_dataset(case, case_logger, chatbot):
    # Ask the chatbot API (in-process mock by default, see CHATBOT_BASE_URL)
    resp = chatbot.chat(case["question_en"], case_id=case["id"])

    metric = GEval(
        name="AXF Expected Behavior",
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
        actual_output=resp["answer"],
        expected_output=case["expected_behavior"],
    )
    with case_logger(
            case["id"],
            test_case,
            category=case["category"],
            session_id=resp["session_id"],
            tool_calls=resp["tool_calls"],
    ):
        assert_test(test_case, [metric])
