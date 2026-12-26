"""LLM judge through a local Claude Code adapter instead of the Claude API.

The adapter (e.g. local_api/claude_adapter.py) is a small HTTP server that runs the Claude Code
CLI (`claude -p --output-format json [--json-schema ...]`) and returns its result:

    POST {base_url}/claude/chat/structured   {"prompt", "schema", "model", <options>}
    POST {base_url}/claude/chat              {"prompt", "model", <options>}
    Authorization: Bearer <ADAPTER_API_KEY>
    → {"success", "content", "structured_output", "session_id", "usage"}

deepeval sees it as a custom model: generate() returns the parsed schema object plus the token
usage. Cost is recorded as unknown (None): the CLI runs on the Claude Code account, not per-token
API billing.

Options sent with every request, to keep each CLI call small and fast (an adapter that doesn't
know them ignores them):
    system_prompt  a short judge prompt instead of Claude Code's default system prompt
    effort         thinking effort (default low; set JUDGE_EFFORT)
    lite           skip MCP servers, tools, skills and session files
"""
import asyncio
import json
import urllib.error
import urllib.request

from deepeval.models import DeepEvalBaseLLM
from deepeval.models.utils import EvaluationCost
from pydantic import BaseModel

# A little longer than the adapter's own CLI timeout (300 s)
DEFAULT_TIMEOUT = 310

JUDGE_SYSTEM_PROMPT = (
    "You are an evaluation judge. Follow the evaluation instructions in the user message exactly "
    "and answer only in the requested JSON format. Do not use tools. Write the reason in English, "
    "whatever language other settings ask for."
)


class LocalAdapterError(RuntimeError):
    pass


class LocalClaudeAdapterModel(DeepEvalBaseLLM):
    def __init__(self, model: str, base_url: str, api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT,
                 effort: str | None = "low", lite: bool = True, system_prompt: str | None = JUDGE_SYSTEM_PROMPT):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.options = {k: v for k, v in
                        {"system_prompt": system_prompt, "effort": effort, "lite": lite}.items() if v}
        super().__init__(model)

    # ---- deepeval interface ----
    def load_model(self, *args, **kwargs):
        return self

    def get_model_name(self, *args, **kwargs) -> str:
        return f"{self.name} (local Claude Code)"

    def supports_structured_outputs(self) -> bool:
        return True

    def supports_log_probs(self) -> bool:
        return False

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **kwargs):
        if schema is None:
            res = self._post("/claude/chat", {"prompt": prompt, "model": self.name, **self.options})
            return res.get("content") or "", self._cost(res)
        res = self._post("/claude/chat/structured",
                         {"prompt": prompt, "schema": schema.model_json_schema(), "model": self.name, **self.options})
        data = res.get("structured_output")
        if data is None:  # no structured output: fall back to JSON in the text
            data = _load_json(res.get("content") or "")
        return schema.model_validate(data), self._cost(res)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **kwargs):
        return await asyncio.to_thread(self.generate, prompt, schema)

    # ---- helpers ----
    @staticmethod
    def _cost(res: dict) -> EvaluationCost:
        """Token usage with an unknown price. Cache reads/writes count as input."""
        u = res.get("usage") or {}
        inp = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return EvaluationCost(None, inp if u else None, u.get("output_tokens"))

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("detail", detail)
            except (ValueError, AttributeError):
                pass
            raise LocalAdapterError(f"POST {path} → {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise LocalAdapterError(f"Cannot reach the local Claude adapter at {self.base_url}: {e}") from None


def _load_json(text: str):
    """The first JSON object in text (models sometimes wrap it in prose or a code fence)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise LocalAdapterError(f"No JSON in the adapter's reply: {text[:200]!r}")
    return json.loads(text[start:end + 1])
