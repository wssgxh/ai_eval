"""用例执行日志。

开始时打印：Input、Expected Output、Actual Output、开始时间
结束时打印：每个指标的分数和 Reason、PASS/FAIL、耗时

用法（pytest 里通过 conftest 的 case_logger fixture 拿到，无需 -s 也能看到输出）：

    with case_logger(case["id"], test_case, category=case["category"]):
        assert_test(test_case, [metric])

Reason 取自 deepeval 记录的本次评估结果（assert_test 内部会复制 metric，原 metric 对象上拿不到）。

传入 RunRecorder 后，每条用例的日志内容同时写入 JSON 文件（一次执行一个文件），供事后审核。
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
    """从 deepeval 当前 test run 中找到这条用例最近一次的指标结果。"""
    run = global_test_run_manager.get_test_run()
    if not run:
        return []
    for tc in reversed(run.test_cases):
        if tc.input == test_case.input and tc.actual_output == test_case.actual_output:
            return tc.metrics_data or []
    return []


def _judge_models(metrics: list[dict]) -> list[str]:
    """去重后的 judge 模型列表，保持出现顺序。"""
    return list(dict.fromkeys(m["evaluation_model"] for m in metrics if m.get("evaluation_model")))


def _sum_usage(items: list[dict]) -> dict:
    """汇总 token 用量。某项为 None（评估模型没返回用量）时按 0 计。"""
    inp = sum(i.get("input_tokens") or 0 for i in items)
    out = sum(i.get("output_tokens") or 0 for i in items)
    cost = sum(i.get("cost_usd") or 0 for i in items)
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out, "cost_usd": round(cost, 6)}


class RunRecorder:
    """一次执行对应一个 JSON 文件。每条用例结束后整体重写，中途中断也不会丢已完成的记录。"""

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
                "usage": _sum_usage([c["usage"] for c in self.cases]),  # 本次执行的评估总消耗
            },
            "cases": self.cases,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)  # 原子替换，避免读到写了一半的文件


class CaseLogger:
    def __init__(
        self,
        console: Console | None = None,
        unsuspend: Callable | None = None,
        recorder: RunRecorder | None = None,
    ):
        # unsuspend：返回上下文管理器，用来临时关闭 pytest 的输出捕获
        self.console = console or Console()
        self._unsuspend = unsuspend or contextlib.nullcontext
        self.recorder = recorder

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

    @contextlib.contextmanager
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
                result.add_row("Reason", Text(m.error or m.reason or "-"))
                result.add_row("Judge", Text(m.evaluation_model or "-", style="magenta"))
                result.add_row(
                    "Tokens",
                    Text(f"in {m.input_tokens or 0:,} / out {m.output_tokens or 0:,}"
                         f"   ${m.evaluation_cost or 0:.6f}", style="dim"),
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
                    "error": m.error,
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
                (f"  ${usage['cost_usd']:.6f}", "dim"),
            )
            self._print(
                Panel(Group(result, Text(""), footer), title=f"Result {case_id}",
                      title_align="left", border_style=style),
                Text(""),  # 和 pytest 的进度符号（. / F）隔开
            )

            if self.recorder:
                self.recorder.add({
                    "case_id": case_id,
                    "category": category,
                    "session_id": session_id,
                    "tool_calls": tool_calls or [],
                    "passed": passed,
                    "input": test_case.input,
                    "expected_output": test_case.expected_output,
                    "actual_output": test_case.actual_output,
                    "metrics": metric_rows,
                    "judge_models": _judge_models(metric_rows),
                    "usage": usage,  # 该用例所有指标的评估消耗之和
                    # 指标之外的失败（如取回答时报错）；指标未通过的原因看 metrics[].reason
                    "error": None if metrics else error,
                    "started_at": started.isoformat(timespec="seconds"),
                    "ended_at": ended.isoformat(timespec="seconds"),
                    "duration_s": round(elapsed, 2),
                })
