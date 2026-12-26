import pytest

from utils.config import judge_available, judge_unavailable_reason

# Mark tests that call an LLM judge with this. They are skipped when no judge is configured:
# no ANTHROPIC_API_KEY and LLM_PROVIDER is not local.
needs_llm = pytest.mark.skipif(not judge_available(), reason=judge_unavailable_reason())
