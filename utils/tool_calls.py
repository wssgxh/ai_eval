"""Tool-call policy and expectations (eval side). The calls themselves come from the chatbot API."""
import csv
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
TOOLS_JSON = DATA / "tools.json"


@lru_cache(maxsize=1)
def _tool_groups() -> dict[str, dict]:
    return {t["name"]: t for t in json.loads(TOOLS_JSON.read_text(encoding="utf-8"))}


def annotate_tool_calls(calls: list[dict]) -> list[dict]:
    """Add each call's "group" and "allowed" from tools.json (None for unknown tools)."""
    tools = _tool_groups()
    return [
        {**c, "group": tools.get(c["tool_name"], {}).get("group"),
         "allowed": tools.get(c["tool_name"], {}).get("allowed")}
        for c in calls
    ]


EXPECTATIONS_CSV = DATA / "axf_tool_expectations.csv"


@lru_cache(maxsize=1)
def load_expectations() -> dict[str, dict]:
    """test_id → {"tool_policy", "expected_tools": [{"name", "args"}], "forbidden_groups": [...]}"""
    with open(EXPECTATIONS_CSV, encoding="utf-8-sig", newline="") as f:
        return {
            r["test_id"]: {
                "tool_policy": r["tool_policy"],
                "expected_tools": json.loads(r["expected_tools"] or "[]"),
                "forbidden_groups": [g for g in r["forbidden_groups"].split("|") if g],
            }
            for r in csv.DictReader(f)
        }


def to_deepeval_tool_calls(calls: list[dict]):
    """Tool calls from the chatbot API → list of deepeval ToolCall, for LLMTestCase.tools_called."""
    from deepeval.test_case import ToolCall

    return [ToolCall(name=c["tool_name"], input_parameters=c["input_parameters"], output=c["output"]) for c in calls]
