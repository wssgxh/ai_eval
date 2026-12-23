import csv
import json
import sqlite3
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DB_PATH = DATA / "axf_tool_calls.db"
RESULTS_CSV = DATA / "axf_ai_mock_evaluation_results.csv"
TOOLS_JSON = DATA / "tools.json"


@lru_cache(maxsize=1)
def _session_map() -> dict[str, str]:
    with open(RESULTS_CSV, encoding="utf-8-sig", newline="") as f:
        return {r["test_id"]: r.get("session_id", "") for r in csv.DictReader(f)}


@lru_cache(maxsize=1)
def _tool_groups() -> dict[str, dict]:
    return {t["name"]: t for t in json.loads(TOOLS_JSON.read_text(encoding="utf-8"))}


def get_session_id(test_id: str) -> str | None:
    return _session_map().get(test_id) or None


def load_tool_calls(session_id: str | None, db_path: str | Path = DB_PATH) -> list[dict]:
    """Return the session's tool calls in call order; [] if session_id is empty."""
    if not session_id:
        return []
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT seq, tool_name, input_parameters, output, status, error, latency_ms, created_at"
            " FROM tool_calls WHERE session_id = ? ORDER BY seq",
            (session_id,),
        ).fetchall()
    finally:
        con.close()
    tools = _tool_groups()
    return [
        {
            **dict(r),
            "input_parameters": json.loads(r["input_parameters"]),
            "output": json.loads(r["output"]) if r["output"] else None,
            "group": tools.get(r["tool_name"], {}).get("group"),
            "allowed": tools.get(r["tool_name"], {}).get("allowed"),
        }
        for r in rows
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
    """DB records → list of deepeval ToolCall, for LLMTestCase.tools_called."""
    from deepeval.test_case import ToolCall

    return [ToolCall(name=c["tool_name"], input_parameters=c["input_parameters"], output=c["output"]) for c in calls]
