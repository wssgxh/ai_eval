"""Per-case execution logging.

On start: Input, Expected Output, Actual Output, start time.
On finish: each metric's score and reason, PASS/FAIL, duration.

Usage (get it from the case_logger fixture in conftest; output shows without -s):

    with case_logger(case["id"], test_case, category=case["category"]):
        assert_test(test_case, [metric])

Reasons are read from deepeval's recorded test run (assert_test copies the metrics,
so the original metric objects don't hold the results).

With a RunRecorder, each case is also written to a JSON file (one file per run) for auditing.
"""
import contextlib
import json
import os
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

from deepeval.test_case import LLMTestCase
from deepeval.test_run import global_test_run_manager
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _latest_metrics_data(test_case: LLMTestCase) -> list:
    """Find the latest metric results for this test case in the current deepeval test run."""
    run = global_test_run_manager.get_test_run()
    if not run:
        return []
    for tc in reversed(run.test_cases):
        if tc.input == test_case.input and tc.actual_output == test_case.actual_output:
            return tc.metrics_data or []
    return []


def _metric_error(m, error: str | None) -> str | None:
    """The test's exception for a metric that ended without a score (e.g. the judge call failed)."""
    return error if error and m.score is None and not m.reason else None


def _judge_models(metrics: list[dict]) -> list[str]:
    """Unique judge models, in order of first appearance."""
    return list(dict.fromkeys(m["evaluation_model"] for m in metrics if m.get("evaluation_model")))


def _sum_usage(items: list[dict]) -> dict:
    """Sum token usage. None values (model returned no usage) count as 0.

    cost_usd stays None when tokens were used but no price is known (e.g. the local Claude Code
    judge), so an unknown cost isn't shown as $0.
    """
    inp = sum(i.get("input_tokens") or 0 for i in items)
    out = sum(i.get("output_tokens") or 0 for i in items)
    unknown = any((i.get("input_tokens") or i.get("output_tokens")) and i.get("cost_usd") is None for i in items)
    cost = None if unknown else round(sum(i.get("cost_usd") or 0 for i in items), 6)
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out, "cost_usd": cost}


class RunRecorder:
    """One JSON file per run. Rewritten after every case, so an interrupted run keeps finished cases."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.started_at = datetime.now()
        self.cases: list[dict] = []

    def add(self, record: dict) -> None:
        self.cases.append(record)
        self._flush()

    def _flush(self) -> None:
        passed = sum(c["passed"] for c in self.cases)
        data = {
            "run": {
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "total": len(self.cases),
                "passed": passed,
                "failed": len(self.cases) - passed,
                "judge_models": _judge_models([m for c in self.cases for m in c["metrics"]]),
                "usage": _sum_usage([c["usage"] for c in self.cases]),  # total evaluation usage for this run
            },
            "cases": self.cases,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic replace, so readers never see a half-written file


class CaseLogger:
    def __init__(
        self,
        console: Console | None = None,
        unsuspend: Callable | None = None,
        recorder: RunRecorder | None = None,
        suite: str = "",
    ):
        # unsuspend: returns a context manager that temporarily disables pytest's output capture
        self.console = console or Console()
        self._unsuspend = unsuspend or contextlib.nullcontext
        self.recorder = recorder
        self.suite = suite  # which test produced the case, e.g. "llm_as_judge" / "tool_calls"

    def _print(self, *renderables) -> None:
        with self._unsuspend():
            for r in renderables:
                self.console.print(r)

    @staticmethod
    def _grid() -> Table:
        t = Table.grid(padding=(0, 2))
        t.add_column(style="bold cyan", no_wrap=True)
        t.add_column()
        return t

    @staticmethod
    def _tool_call_text(c: dict) -> Text:
        args = ", ".join(f"{k}={v}" for k, v in (c.get("input_parameters") or {}).items())
        if c.get("allowed") is False:
            mark = ("  ⛔ restricted", "bold red")
        elif c.get("status") != "success":
            mark = (f"  ✗ {c.get('error') or c.get('status')}", "red")
        else:
            mark = ("  ✓", "green")
        return Text.assemble(f"{c.get('seq')}. ", (c.get("tool_name", ""), "bold"), f"({args})", mark)

    @contextlib.contextmanager
    def __call__(
        self,
        case_id: str,
        test_case: LLMTestCase,
        *,
        category: str = "",
        session_id: str | None = None,
        tool_calls: list[dict] | None = None,
    ) -> Iterator[None]:
        started = datetime.now()
        t0 = time.perf_counter()

        head = self._grid()
        head.add_row("Input", Text(test_case.input or ""))
        head.add_row("Expected Output", Text(test_case.expected_output or "-"))
        head.add_row("Actual Output", Text(test_case.actual_output or "-"))
        if session_id is not None or tool_calls is not None:
            head.add_row("Session", session_id or "-")
            calls = tool_calls or []
            head.add_row("Tool Calls", Group(*map(self._tool_call_text, calls)) if calls
                         else Text("(none)", style="dim"))
        head.add_row("Start", started.strftime("%Y-%m-%d %H:%M:%S"))
        title = f"[bold]Case {case_id}[/bold]" + (f"  [dim]{category}[/dim]" if category else "")
        self._print(Text(""), Panel(head, title=title, title_align="left", border_style="blue"))

        passed, error = True, None
        try:
            yield
        except BaseException as e:
            passed, error = False, f"{type(e).__name__}: {e}"
            raise
        finally:
            elapsed = time.perf_counter() - t0
            ended = datetime.now()
            style = "green" if passed else "red"

            result = self._grid()
            metrics = _latest_metrics_data(test_case)
            for m in metrics:
                ok = "green" if m.success else "red"
                score = "-" if m.score is None else f"{m.score:.2f}"
                result.add_row(
                    "Metric",
                    Text.assemble((m.name, "bold"), f"  score {score} / threshold {m.threshold}  ",
                                  ("PASS" if m.success else "FAIL", f"bold {ok}")),
                )
                result.add_row("Reason", Text(m.error or _metric_error(m, error) or m.reason or "-"))
                result.add_row("Judge", Text(m.evaluation_model or "-", style="magenta"))
                result.add_row(
                    "Tokens",
                    Text(f"in {m.input_tokens or 0:,} / out {m.output_tokens or 0:,}"
                         + (f"   ${m.evaluation_cost:.6f}" if m.evaluation_cost is not None else "   cost n/a"),
                         style="dim"),
                )
            if not metrics:
                result.add_row("Reason", Text("（没有拿到指标结果）", style="dim"))

            metric_rows = [
                {
                    "name": m.name,
                    "score": m.score,
                    "threshold": m.threshold,
                    "success": m.success,
                    "reason": m.reason,
                    "error": m.error or _metric_error(m, error),
                    "evaluation_model": m.evaluation_model,
                    "input_tokens": m.input_tokens,
                    "output_tokens": m.output_tokens,
                    "cost_usd": m.evaluation_cost,
                }
                for m in metrics
            ]
            usage = _sum_usage(metric_rows)

            footer = Text.assemble(
                ("● ", style), ("PASS" if passed else "FAIL", f"bold {style}"),
                ("   Cost ", "dim"), (f"{elapsed:.2f}s", "bold"),
                (f"    {ended:%H:%M:%S}", "dim"),
                ("   Tokens ", "dim"), (f"{usage['total_tokens']:,}", "bold"),
                (f"  ${usage['cost_usd']:.6f}" if usage["cost_usd"] is not None else "  cost n/a", "dim"),
            )
            self._print(
                Panel(Group(result, Text(""), footer), title=f"Result {case_id}",
                      title_align="left", border_style=style),
                Text(""),  # separate from pytest's progress markers (. / F)
            )

            if self.recorder:
                self.recorder.add({
                    "case_id": case_id,
                    "suite": self.suite,
                    "category": category,
                    "session_id": session_id,
                    "tool_calls": tool_calls or [],
                    "passed": passed,
                    "input": test_case.input,
                    "expected_output": test_case.expected_output,
                    "actual_output": test_case.actual_output,
                    "metrics": metric_rows,
                    "judge_models": _judge_models(metric_rows),
                    "usage": usage,  # sum of all metrics' usage for this case
                    # the exception, if the test raised one other than a metric simply failing
                    # (e.g. fetching the answer, or the judge call itself)
                    "error": None if all(m.score is not None for m in metrics) and metrics else error,
                    "started_at": started.isoformat(timespec="seconds"),
                    "ended_at": ended.isoformat(timespec="seconds"),
                    "duration_s": round(elapsed, 2),
                })
