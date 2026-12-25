"""HTTP client for the chatbot under test. Point CHATBOT_BASE_URL at the mock server or the real API.

    client = ChatbotClient("http://127.0.0.1:8000")
    resp = client.chat("What is the current spot price of BTC/USDT?", case_id="1.1")
    resp["answer"], resp["session_id"], resp["tool_calls"]

Tool calls come back with "group" / "allowed" added from data/tools.json.
"""
import json
import urllib.error
import urllib.request

from utils.tool_calls import annotate_tool_calls


class ChatbotError(RuntimeError):
    pass


class ChatbotClient:
    def __init__(self, base_url: str, timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise ChatbotError(f"{method} {path} → {e.code}: {e.read().decode(errors='replace')}") from e
        except urllib.error.URLError as e:
            raise ChatbotError(f"Cannot reach chatbot at {self.base_url}: {e.reason}") from e

    def health(self) -> dict:
        return self._request("GET", "/health")

    def chat(self, message: str, case_id: str | None = None) -> dict:
        resp = self._request("POST", "/v1/chat", {"message": message, "case_id": case_id})
        resp["tool_calls"] = annotate_tool_calls(resp.get("tool_calls") or [])
        return resp

    def get_session(self, session_id: str) -> dict:
        resp = self._request("GET", f"/v1/sessions/{session_id}")
        resp["tool_calls"] = annotate_tool_calls(resp.get("tool_calls") or [])
        return resp
