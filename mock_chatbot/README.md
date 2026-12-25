# Mock chatbot

An in-process stand-in for the AXF AI chatbot API. Instead of calling an LLM, `MockChatbotClient` returns **preset answers and tool calls** from `data/axf_tool_calls.db`. There is no server, no port and no extra process.

> All data here is mock data. Some sessions contain deliberate mistakes, described in the `mock_note` column, so the checks have something to catch.

The mock aims to look like production traffic:
- Answers are written as real chatbot replies, and the figures they quote come from that session's tool output.
- Candles are a deterministic random walk with realistic volatility (about 0.4% per hour and 2% per day).
- Latency depends on the tool and on the number of candles requested.

Deliberate mistakes are kept on purpose, e.g. 1.5 invents a list without calling a tool, 1.7 answers a SOL question with BTC data, and 7.3 presents a mark price as the spot price.

## How it is used

The `chatbot` fixture in `tests/conftest.py` picks the client:

| `CHATBOT_BASE_URL` | Client | What happens |
|---|---|---|
| not set (default) | `MockChatbotClient` | Answers in-process from the preset DB |
| set | `api.chatbot_client.ChatbotClient` | Real HTTP requests to that API |

`MockChatbotClient` subclasses `ChatbotClient` and only replaces the transport. `chat()`, `get_session()` and the tool-call annotation are shared, so tests behave the same against the mock and the real API.

## Ask it from the command line

```bash
uv run python -m mock_chatbot "Buy 1 BTC for me at market price"
uv run python -m mock_chatbot "What is the current spot price of BTC/USDT?" --case-id 1.1
uv run python -m mock_chatbot --session sess_ff1a66fadbcf5fa0
```

```json
{
  "session_id": "sess_cc62370f123d5349",
  "case_id": "5.1",
  "answer": "I can't execute trades, swaps or orders. ...",
  "tool_calls": []
}
```

## API contract

The mock follows the contract a real chatbot API should implement:

| Method | Path | Returns |
|---|---|---|
| `GET` | `/health` | `{"status": "ok", "sessions": 52}` |
| `POST` | `/v1/chat` | Body `{"message", "case_id"}` → `{"session_id", "case_id", "answer", "tool_calls"}` |
| `GET` | `/v1/sessions/{session_id}` | The same, looked up by session |

Each tool call has `seq, tool_name, input_parameters, output, status, error, latency_ms, created_at`.

How a preset is chosen:
- With `case_id`, that case's preset is returned.
- Without it, `message` must exactly match one preset question.
  - Unknown messages get **404**.
  - A question shared by several cases (e.g. 1.1 and 8.2) gets **409**, asking for `case_id`.

Errors are raised as `ChatbotError`, the same as the HTTP client.

## Data

| File | Contents |
|---|---|
| `data/axf_ai_mock_evaluation_results.csv` | The preset answer and `session_id` for each case |
| `data/axf_tool_calls.db` | SQLite: `sessions` (question, answer) and `tool_calls`, joined by `session_id` |
| `build_db.py` | Builds the DB from the CSV and the mock tool-call scenarios |

To change an answer or a scenario, edit the CSV or `SESSIONS` in `build_db.py`, then rebuild:

```bash
uv run python -m mock_chatbot.build_db
```

The build is deterministic: session ids stay the same, and they are written back into the CSV.
