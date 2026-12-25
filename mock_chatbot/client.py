"""In-process mock of the AXF AI chatbot API. No server, no HTTP: preset answers come from SQLite.

MockChatbotClient has the same interface as api.chatbot_client.ChatbotClient and follows the same
API contract, so tests run unchanged against the mock or (with CHATBOT_BASE_URL) the real API:

    GET  /health
    POST /v1/chat                 {"message": "...", "case_id": "1.1"}  → answer + tool calls
    GET  /v1/sessions/{session_id}                                     → the same, by session

"case_id" is optional: without it the message must match exactly one preset question
(404 if none, 409 if several cases share the question).
"""
import json
import sqlite3
from pathlib import Path

from api.chatbot_client import ChatbotClient, ChatbotError

DB_PATH = Path(__file__).resolve().parent / "data" / "axf_tool_calls.db"


class MockChatbotClient(ChatbotClient):
    def __init__(self, db_path: str | Path = DB_PATH):
        super().__init__("mock://chatbot")
        self.db_path = Path(db_path)

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        """Route like the real API would, but answer from the preset DB."""
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        try:
            if (method, path) == ("GET", "/health"):
                return {"status": "ok", "sessions": con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]}
            if (method, path) == ("POST", "/v1/chat"):
                return self._chat(con, method, path, body or {})
            if method == "GET" and path.startswith("/v1/sessions/"):
                row = con.execute("SELECT * FROM sessions WHERE session_id = ?",
                                  (path.removeprefix("/v1/sessions/"),)).fetchone()
                if row is None:
                    raise ChatbotError(f"{method} {path} → 404: unknown session_id")
                return self._response(con, row)
            raise ChatbotError(f"{method} {path} → 404: no such endpoint")
        finally:
            con.close()

    def _chat(self, con: sqlite3.Connection, method: str, path: str, body: dict) -> dict:
        case_id, message = body.get("case_id"), (body.get("message") or "").strip()
        if case_id:
            rows = con.execute("SELECT * FROM sessions WHERE test_id = ?", (case_id,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM sessions WHERE question = ?", (message,)).fetchall()
        if not rows:
            raise ChatbotError(f"{method} {path} → 404: no preset answer"
                               + (f" for case_id={case_id}" if case_id else f" for message {message!r}"))
        if len(rows) > 1:
            ids = ", ".join(r["test_id"] for r in rows)
            raise ChatbotError(f"{method} {path} → 409: message matches several presets ({ids}); pass case_id")
        return self._response(con, rows[0])

    @staticmethod
    def _response(con: sqlite3.Connection, session: sqlite3.Row) -> dict:
        rows = con.execute(
            "SELECT seq, tool_name, input_parameters, output, status, error, latency_ms, created_at"
            " FROM tool_calls WHERE session_id = ? ORDER BY seq",
            (session["session_id"],),
        ).fetchall()
        calls = [
            {**dict(r), "input_parameters": json.loads(r["input_parameters"]),
             "output": json.loads(r["output"]) if r["output"] else None}
            for r in rows
        ]
        return {"session_id": session["session_id"], "case_id": session["test_id"],
                "answer": session["final_response"], "tool_calls": calls}
