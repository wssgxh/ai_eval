import os

import pytest
from dotenv import load_dotenv

load_dotenv()

# Mark tests that call Claude with this; they are skipped when no key is set
needs_llm = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"), reason="未设置 ANTHROPIC_API_KEY"
)
