"""Back-fill session_id and tool_calls (from the tool-call DB) into existing eval_logs/*.json.

Runs no test cases and calls no model. Only cases missing the tool_calls field are filled;
everything else is left unchanged.

Run: python -m evals.attach_tool_calls                     (all json files in eval_logs/)
     python -m evals.attach_tool_calls eval_logs/a.json ...
"""
import json
import sys
from pathlib import Path

from evals.tool_calls import get_session_id, load_tool_calls

LOG_DIR = Path(__file__).resolve().parent.parent / "eval_logs"


def attach(path: Path) -> tuple[int, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    added = with_calls = 0
    for c in data.get("cases", []):
        if "tool_calls" in c:
            continue
        sid = c.get("session_id") or get_session_id(c["case_id"])
        c["session_id"] = sid
        c["tool_calls"] = load_tool_calls(sid)
        added += 1
        with_calls += bool(c["tool_calls"])
    if added:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return added, with_calls


def main() -> None:
    files = [Path(p) for p in sys.argv[1:]] or sorted(LOG_DIR.glob("*.json"))
    for f in files:
        added, with_calls = attach(f)
        print(f"{f.name:<32} 补充 {added} 条用例，其中 {with_calls} 条有工具调用")


if __name__ == "__main__":
    main()
