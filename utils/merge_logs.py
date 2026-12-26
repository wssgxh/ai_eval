"""Merge several eval_logs/run_*.json into one file, in the same format as a single run,
so it opens directly in the viewer.

Run: python -m utils.merge_logs a.json b.json c.json [-o eval_logs/merged.json]

When the same case of the same test (case_id + metric names) appears in several files, the one
with the latest start time is kept. The LLM-judge and tool-call tests share case_ids, so the
metric names tell them apart.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from utils.case_logger import _judge_models, _sum_usage


def _id_key(case_id: str) -> tuple:
    # "1.10" sorts after "1.9"
    return tuple(int(p) if p.isdigit() else p for p in case_id.split("."))


def _case_key(c: dict) -> tuple:
    return c["case_id"], tuple(sorted(m["name"] for m in c.get("metrics") or []))


def merge(paths: list[Path], dedupe: bool = True) -> dict:
    """dedupe=False keeps every case (parts of one parallel run never repeat a case)."""
    latest: dict[tuple, dict] = {}
    for p in paths:
        for i, c in enumerate(json.loads(p.read_text(encoding="utf-8"))["cases"]):
            key = _case_key(c) if dedupe else (p.name, i)
            old = latest.get(key)
            if old is None or c["started_at"] >= old["started_at"]:
                latest[key] = {**c, "source_file": p.name}

    cases = sorted(latest.values(), key=lambda c: (_id_key(c["case_id"]), c["started_at"]))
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
          f"  ·  {r['usage']['total_tokens']:,} tokens  ·  {'cost n/a' if r['usage']['cost_usd'] is None else f"${r['usage']['cost_usd']:.4f}"}")


if __name__ == "__main__":
    main()
