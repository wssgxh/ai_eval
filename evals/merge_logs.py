"""把多份 eval_logs/run_*.json 合成一份，格式与单次执行相同，可直接用 viewer 打开。

运行：python -m evals.merge_logs a.json b.json c.json [-o eval_logs/merged.json]

同一个 case_id 出现在多份记录里时，保留开始时间最晚的那次。
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from evals.case_logger import _judge_models, _sum_usage


def _id_key(case_id: str) -> tuple:
    # "1.10" 排在 "1.9" 之后
    return tuple(int(p) if p.isdigit() else p for p in case_id.split("."))


def merge(paths: list[Path]) -> dict:
    latest: dict[str, dict] = {}
    for p in paths:
        for c in json.loads(p.read_text(encoding="utf-8"))["cases"]:
            old = latest.get(c["case_id"])
            if old is None or c["started_at"] >= old["started_at"]:
                latest[c["case_id"]] = {**c, "source_file": p.name}

    cases = sorted(latest.values(), key=lambda c: _id_key(c["case_id"]))
    passed = sum(c["passed"] for c in cases)
    return {
        "run": {
            "started_at": min(c["started_at"] for c in cases),
            "updated_at": max(c["ended_at"] for c in cases),
            "total": len(cases),
            "passed": passed,
            "failed": len(cases) - passed,
            "judge_models": _judge_models([m for c in cases for m in c.get("metrics") or []]),
            "usage": _sum_usage([c.get("usage") or {} for c in cases]),
            "merged_from": [p.name for p in paths],
        },
        "cases": cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()

    out = args.output or args.files[0].parent / f"merged_{datetime.now():%Y%m%d_%H%M%S}.json"
    data = merge(args.files)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    r = data["run"]
    print(f"{out}  ·  {r['total']} cases  ·  {r['passed']} passed / {r['failed']} failed"
          f"  ·  {r['usage']['total_tokens']:,} tokens  ·  ${r['usage']['cost_usd']:.4f}")


if __name__ == "__main__":
    main()
