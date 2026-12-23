import os

import pytest
from dotenv import load_dotenv

load_dotenv()

# 需要调用 Claude 的测试打上这个标记；没有 Key 时自动跳过
needs_llm = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"), reason="未设置 ANTHROPIC_API_KEY"
)
