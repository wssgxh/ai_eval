"""Model configuration. Values come from .env (or the environment); defaults are used otherwise.

    JUDGE_MODEL=claude-haiku-5-5   # LLM-as-a-judge model
"""
import os

from deepeval.models import AnthropicModel
from dotenv import load_dotenv

load_dotenv()

DEFAULT_JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL

# USD per token (input, output), for cost reporting only. deepeval 4.3.7 has no pricing for
# these models, so without this the cost is recorded as 0. Source: platform.claude.com docs.
PRICING = {
    "claude-haiku-5-5": (0.10 / 1e6, 0.50 / 1e6),  # prompts up to 100k tokens
    "claude-sonnet-5-6": (2.00 / 1e6, 10.00 / 1e6),
    "claude-opus-5-6": (4.00 / 1e6, 20.00 / 1e6),
    "claude-fable-5-2": (8.00 / 1e6, 40.00 / 1e6),
}


def get_judge_model(model: str = JUDGE_MODEL, api_key: str | None = None) -> AnthropicModel:
    input_price, output_price = PRICING.get(model, (None, None))
    judge = AnthropicModel(
        model=model,
        api_key=api_key,
        cost_per_input_token=input_price,
        cost_per_output_token=output_price,
    )
    # deepeval 4.3.7 doesn't know these models, so it leaves structured outputs off and parses
    # JSON out of free text, which occasionally fails and leaves the metric without a score.
    # These models support output_config.format; deepeval falls back to text parsing if the API
    # rejects the schema.
    if model in PRICING and judge.model_data.supports_structured_outputs is None:
        judge.model_data.supports_structured_outputs = True
    return judge
