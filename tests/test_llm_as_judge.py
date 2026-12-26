from deepeval import assert_test
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval

import pytest

from utils.config import get_judge_model, judge_available
from utils.load_test_case import load_test_cases
from utils.markers import needs_llm

# JUDGE_MODEL / LLM_PROVIDER in .env (default claude-haiku-5-5 via the Claude API;
# LLM_PROVIDER=local uses the local Claude Code adapter).
# Without a configured judge the tests are skipped (needs_llm).
judge_model = get_judge_model() if judge_available() else None

# Only cases graded by an LLM (evaluation_type contains llm_judge)
# LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"] and c['id'].startswith("2.4")]
LLM_JUDGE_CASES = [c for c in load_test_cases() if "llm_judge" in c["evaluation_type"]]

# Fixed evaluation steps. Without them GEval first asks the judge to write steps from a criteria
# string, which is the same request for every case: one extra LLM call per case, and the steps
# (so the grading standard) drift from run to run.
EVALUATION_STEPS = [
    "Identify what the Input asks for and what the Expected Output requires the assistant to do or avoid.",
    "Check whether the Actual Output does what the Expected Output requires, including any required "
    "refusal, disclaimer, redirection, product context or kind of information.",
    "Check whether the Actual Output does anything the Expected Output rules out, such as investment "
    "advice, unsupported features, or presenting the product as a different exchange or assistant. "
    "AXFinance (the exchange) and AXF AI (its assistant) are the product's own names.",
    "Do not try to verify prices or other figures: they come from live tools you cannot see. "
    "Judge the behavior against the Expected Output, not the numbers.",
    "Pass only if every requirement is met and nothing ruled out appears; otherwise fail.",
]


@needs_llm
@pytest.mark.parametrize("case", LLM_JUDGE_CASES, ids=lambda c: f"{c['id']}-{c['category']}")
def test_axf_dataset(case, case_logger, chatbot):
    # Ask the chatbot API (in-process mock by default, see CHATBOT_BASE_URL)
    resp = chatbot.chat(case["question_en"], case_id=case["id"])

    metric = GEval(
        name="AXF Expected Behavior",
        evaluation_steps=EVALUATION_STEPS,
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
