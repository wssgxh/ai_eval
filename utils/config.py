"""Model configuration. Values come from .env (or the environment); defaults are used otherwise.

    LLM_PROVIDER=online            # online (default): Claude API, needs ANTHROPIC_API_KEY
                                   # local: the local Claude Code adapter, no Claude API calls
    JUDGE_MODEL=claude-haiku-5-5   # LLM-as-a-judge model

    # local provider only
    LOCAL_JUDGE_URL=http://127.0.0.1:8000   # adapter address
    ADAPTER_API_KEY=...                     # optional; only if the adapter requires a Bearer token
    JUDGE_EFFORT=low                        # CLI thinking effort
    LOCAL_JUDGE_LITE=1                      # 0 = full Claude Code environment per call
"""
import os

from deepeval.models import AnthropicModel, DeepEvalBaseLLM
from dotenv import load_dotenv

from utils.local_judge import LocalClaudeAdapterModel

load_dotenv()

JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "claude-haiku-5-5"

LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "online").strip().lower()
if LLM_PROVIDER not in {"online", "local"}:
    # Fail loudly: a typo must not silently fall back to the paid API, or skip every judged test
    raise ValueError(f"Unknown LLM_PROVIDER={LLM_PROVIDER!r} in .env; use online or local")
USE_LOCAL_JUDGE = LLM_PROVIDER == "local"

LOCAL_JUDGE_URL = os.getenv("LOCAL_JUDGE_URL") or "http://127.0.0.1:8000"
ADAPTER_API_KEY = os.getenv("ADAPTER_API_KEY") or None
JUDGE_EFFORT = os.getenv("JUDGE_EFFORT") or "low"
LOCAL_JUDGE_LITE = os.getenv("LOCAL_JUDGE_LITE", "1") != "0"

# USD per token (input, output), for cost reporting only. deepeval 4.3.7 has no pricing for
# these models, so without this the cost is recorded as 0. Source: platform.claude.com docs.
PRICING = {
    "claude-haiku-5-5": (0.10 / 1e6, 0.50 / 1e6),  # prompts up to 100k tokens
    "claude-sonnet-5-6": (2.00 / 1e6, 10.00 / 1e6),
    "claude-opus-5-6": (4.00 / 1e6, 20.00 / 1e6),
    "claude-fable-5-2": (8.00 / 1e6, 40.00 / 1e6),
}


def judge_available() -> bool:
    """Whether LLM-judged tests can run: the local adapter is selected, or a Claude API key is set."""
    return USE_LOCAL_JUDGE or bool(os.getenv("ANTHROPIC_API_KEY"))


def judge_unavailable_reason() -> str:
    return "No LLM judge: set ANTHROPIC_API_KEY, or LLM_PROVIDER=local for the local Claude Code adapter"


def get_judge_model(model: str = JUDGE_MODEL) -> DeepEvalBaseLLM:
    """The judge for LLM_PROVIDER: the local Claude Code adapter, or the Claude API."""
    if USE_LOCAL_JUDGE:
        return LocalClaudeAdapterModel(model, LOCAL_JUDGE_URL, api_key=ADAPTER_API_KEY,
                                       effort=JUDGE_EFFORT, lite=LOCAL_JUDGE_LITE)
    return _anthropic_judge(model)


def _anthropic_judge(model: str) -> AnthropicModel:
    """Claude API judge; AnthropicModel reads ANTHROPIC_API_KEY from the environment."""
    input_price, output_price = PRICING.get(model, (None, None))
    judge = AnthropicModel(model=model, cost_per_input_token=input_price, cost_per_output_token=output_price)
    # deepeval 4.3.7 doesn't know these models, so it leaves structured outputs off and parses
    # JSON out of free text, which occasionally fails and leaves the metric without a score.
    # These models support output_config.format; deepeval falls back to text parsing if the API
    # rejects the schema.
    if model in PRICING and judge.model_data.supports_structured_outputs is None:
        judge.model_data.supports_structured_outputs = True
    return judge
