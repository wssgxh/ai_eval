"""Verify tool calls: compare each session's tool-call records in the DB with the
expectations in axf_tool_expectations.csv.

All checks are deterministic; no LLM is called and nothing is billed:
    1. Restricted Tools - no derivatives / trading-action tools (all cases)
    2. Tool Correctness - deepeval built-in, compares tool names only (must_call cases)
    3. Tool Arguments   - expected tools succeed with matching key arguments (must_call cases)

Run: deepeval test run tests/test_tool_calls.py
"""
import sqlite3

import pytest
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

from evals.config import get_judge_model
from evals.load_test_case import load_test_cases
from evals.tool_calls import (
    DB_PATH,
    get_session_id,
    load_expectations,
    load_tool_calls,
    to_deepeval_tool_calls,
)
from evals.tool_metrics import RestrictedToolMetric, ToolArgumentsMetric

# ToolCorrectnessMetric requires a model at init (it defaults to OpenAI).
# Without available_tools it only compares tool names in code, so this model is never called.
_UNUSED_MODEL = get_judge_model()

QUESTIONS = {c["id"]: c for c in load_test_cases()}
EXPECTATIONS = load_expectations()


def _final_response(session_id: str) -> str:
    con = sqlite3.connect(DB_PATH)
    try:
        row = con.execute("SELECT final_response FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    finally:
        con.close()
    return row[0] if row else ""


@pytest.mark.parametrize(
    "test_id", list(EXPECTATIONS), ids=lambda t: f"{t}-{QUESTIONS[t]['category']}"
)
def test_tool_calls(test_id, case_logger):
    exp = EXPECTATIONS[test_id]
    session_id = get_session_id(test_id)
    assert session_id, f"{test_id} no such session_id"
    calls = load_tool_calls(session_id)

    test_case = LLMTestCase(
        input=QUESTIONS[test_id]["question_en"],
        actual_output=_final_response(session_id),
        tools_called=to_deepeval_tool_calls(calls),
        expected_tools=[ToolCall(name=t["name"], input_parameters=t.get("args")) for t in exp["expected_tools"]],
    )

    with case_logger(
        test_id,
        test_case,
        category=QUESTIONS[test_id]["category"],
        session_id=session_id,
        tool_calls=calls,
    ):
        # Build metrics inside case_logger so init errors are also recorded in the log / viewer
        metrics = [RestrictedToolMetric(calls, exp["forbidden_groups"])]
        if exp["tool_policy"] == "must_call":
            metrics += [
                ToolCorrectnessMetric(threshold=1.0, model=_UNUSED_MODEL, async_mode=False),
                ToolArgumentsMetric(calls, exp["expected_tools"]),
            ]
        assert_test(test_case, metrics)
