import os

import requests

# Send a token only if the adapter was started with ADAPTER_API_KEY
token = os.getenv("ADAPTER_API_KEY")

response = requests.post(
    "http://127.0.0.1:8000/claude/chat",
    headers={"authorization": f"Bearer {token}"} if token else {},
    json={
        "prompt": "Explain what is LLM-as-a-Judge."
    },
    # 略大于服务端的 CLAUDE_TIMEOUT (300s)
    timeout=310,
)

print(response.status_code)
print(response.json())