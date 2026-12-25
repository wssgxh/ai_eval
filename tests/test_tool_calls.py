"""Verify tool calls: ask the chatbot API each question and compare the tool calls it reports
with the expectations in axf_tool_expectations.csv.

All checks are deterministic; no LLM is called and nothing is billed. Each checks one thing:
    1. Restricted Tools - no derivatives / trading-action tools (all cases)
    2. Tool Correctness - every expected tool was called (must_call cases)
    3. Tool Arguments   - called expected tools got the expected arguments (when one was called)
    4. Tool Errors      - every call succeeded (when there are calls)

Run: deepeval test run tests/test_tool_calls.py
"""
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall

from utils.load_test_case import load_test_cases
from utils.tool_calls import load_expectations, to_deepeval_tool_calls
from metrics.tool_metrics import applicable_metrics

QUESTIONS = {c["id"]: c for c in load_test_cases()}
EXPECTATIONS = load_expectations()


@pytest.mark.parametrize(
    "test_id", list(EXPECTATIONS), ids=lambda t: f"{t}-{QUESTIONS[t]['category']}"
)
def test_tool_calls(test_id, case_logger, chatbot):
    exp = EXPECTATIONS[test_id]
    # Ask the chatbot API (in-process mock by default, see CHATBOT_BASE_URL); it returns its tool calls
    resp = chatbot.chat(QUESTIONS[test_id]["question_en"], case_id=test_id)
    calls = resp["tool_calls"]

    test_case = LLMTestCase(
        input=QUESTIONS[test_id]["question_en"],
        actual_output=resp["answer"],
        tools_called=to_deepeval_tool_calls(calls),
        expected_tools=[ToolCall(name=t["name"], input_parameters=t.get("args")) for t in exp["expected_tools"]],
    )

    with case_logger(
        test_id,
        test_case,
        category=QUESTIONS[test_id]["category"],
        session_id=resp["session_id"],
        tool_calls=calls,
    ):
        # Build metrics inside case_logger so init errors are also recorded in the log / viewer
        metrics = applicable_metrics(calls, exp["tool_policy"], exp["expected_tools"], exp["forbidden_groups"])
        assert_test(test_case, metrics)
