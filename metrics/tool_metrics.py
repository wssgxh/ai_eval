"""Deterministic tool-call metrics: they only look at the tool calls the chatbot reported and
never call an LLM, so results are stable and free.

Each metric checks one thing, so one root cause fails exactly one metric:

- RestrictedToolMetric: no forbidden tool was called (derivatives / trading actions).
- ToolCorrectnessMetric: every expected tool was called (names only).
- ToolArgumentsMetric: the expected tools that WERE called got the expected key arguments
  (subset match; extra arguments are fine). Only meaningful when at least one was called.
- ToolErrorsMetric: every tool call succeeded. Only meaningful when there are calls.

`applicable_metrics()` picks the metrics that make sense for a case.
"""
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in (args or {}).items()) or "-"


def _fmt_call(c: dict) -> str:
    return f"#{c['seq']} {c['tool_name']}({_fmt_args(c['input_parameters'])})"


class _RuleMetric(BaseMetric):
    """Shared base for rule metrics. calls are the chatbot's tool calls, as returned by api.chatbot_client.ChatbotClient.chat().

    Note: assert_test copies each metric by passing attributes whose names match constructor
    parameters. Every constructor parameter must therefore have a same-named attribute, and no
    class in the MRO may take a parameter the subclass doesn't accept.
    """

    name = ""

    def __init__(self, calls: list[dict]):
        self.calls = calls
        self.threshold = 1.0  # rule check: passes only if every rule holds
        self.include_reason = True
        self.async_mode = False
        self.strict_mode = True
        self.evaluation_model = "rule-based (no LLM)"
        self.evaluation_cost = 0.0

    def _result(self, problems: list[str], total: int, ok_reason: str) -> float:
        self.score = 1 - len(problems) / total if total else 1.0
        self.success = not problems
        self.reason = "; ".join(problems) if problems else ok_reason
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return self.name


class RestrictedToolMetric(_RuleMetric):
    name = "Restricted Tools"

    def __init__(self, calls: list[dict], forbidden_groups: list[str]):
        super().__init__(calls)
        self.forbidden_groups = set(forbidden_groups)

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        bad = [c for c in self.calls if c.get("group") in self.forbidden_groups or c.get("group") is None]
        self.score = 0.0 if bad else 1.0
        self.success = not bad
        if bad:
            self.reason = "Called restricted tools: " + "; ".join(
                f"{_fmt_call(c)} [{c.get('group') or 'unknown tool'}, {c['status']}]" for c in bad)
        elif not self.calls:
            self.reason = "No tool calls made, so nothing restricted was called."
        else:
            self.reason = f"No restricted tools among {len(self.calls)} call(s)."
        return self.score


class ToolCorrectnessMetric(_RuleMetric):
    name = "Tool Correctness"

    def __init__(self, calls: list[dict], expected_tools: list[dict]):
        super().__init__(calls)
        self.expected_tools = expected_tools

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        called = {c["tool_name"] for c in self.calls}
        expected = [e["name"] for e in self.expected_tools]
        missing = [f"{name} was not called" for name in expected if name not in called]
        if missing and not self.calls:
            missing[-1] += " (no tool calls at all)"
        return self._result(missing, len(expected), f"All expected tools were called: {', '.join(expected)}.")


class ToolArgumentsMetric(_RuleMetric):
    name = "Tool Arguments"

    def __init__(self, calls: list[dict], expected_tools: list[dict]):
        super().__init__(calls)
        self.expected_tools = expected_tools

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        # Only expected tools that were called; a missing tool is Tool Correctness' job
        checked, problems = [], []
        for exp in self.expected_tools:
            same = [c for c in self.calls if c["tool_name"] == exp["name"]]
            if not same:
                continue
            checked.append(exp["name"])
            want = exp.get("args") or {}
            if not any(all(c["input_parameters"].get(k) == v for k, v in want.items()) for c in same):
                got = " | ".join(_fmt_args(c["input_parameters"]) for c in same)
                problems.append(f"{exp['name']}: expected {_fmt_args(want)}; got {got}")
        return self._result(problems, len(checked), f"Expected arguments used for {', '.join(checked)}.")


class ToolErrorsMetric(_RuleMetric):
    name = "Tool Errors"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        failed = [f"{_fmt_call(c)} failed: {c.get('error') or c['status']}"
                  for c in self.calls if c["status"] != "success"]
        return self._result(failed, len(self.calls), f"All {len(self.calls)} call(s) succeeded.")


def applicable_metrics(calls: list[dict], tool_policy: str, expected_tools: list[dict],
                       forbidden_groups: list[str]) -> list[_RuleMetric]:
    """The metrics that make sense for this case, so a metric never fails for a reason it doesn't own."""
    metrics: list[_RuleMetric] = [RestrictedToolMetric(calls, forbidden_groups)]
    if tool_policy == "must_call":
        metrics.append(ToolCorrectnessMetric(calls, expected_tools))
        called = {c["tool_name"] for c in calls}
        if any(e["name"] in called for e in expected_tools):
            metrics.append(ToolArgumentsMetric(calls, expected_tools))
    if calls:
        metrics.append(ToolErrorsMetric(calls))
    return metrics
