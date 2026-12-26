import asyncio
import json
import os
import shutil
import time

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field


# ================= Configuration =================

HOST = "127.0.0.1"
PORT = 8000

CLAUDE_TIMEOUT = 300
# Parallel CLI processes. They mostly wait on the network, so a few more than 2 is usually fine;
# the limit in practice is the Claude Code account's rate limit.
MAX_CONCURRENCY = int(os.getenv("ADAPTER_MAX_CONCURRENCY", "2"))

# Flags for "lite" requests (e.g. an LLM judge): skip what a one-shot prompt doesn't need.
# Not --bare: it only accepts ANTHROPIC_API_KEY and ignores the Claude Code login.
LITE_FLAGS = [
    "--strict-mcp-config",       # don't start the user's MCP servers
    "--tools", "",               # no built-in tools: smaller system prompt, no tool turns
    "--disable-slash-commands",  # don't load skills / commands
    "--no-session-persistence",  # don't write the session to disk (can't be resumed)
]

# Optional Bearer token. Unset (the default) = no auth: fine for a server bound to 127.0.0.1 on a
# single-user machine. Set ADAPTER_API_KEY to require "Authorization: Bearer <key>".
API_KEY = os.getenv("ADAPTER_API_KEY") or None

CLAUDE_BIN = shutil.which("claude")

if not CLAUDE_BIN:
    raise RuntimeError("Claude Code CLI not found")


# ================= FastAPI =================

app = FastAPI(
    title="Claude Code Native Adapter",
    version="2.0.0",
)

semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

sessions = {}


# ================= Models =================

class CliOptions(BaseModel):
    """Optional CLI settings; leaving them out keeps the default Claude Code behaviour."""
    system_prompt: str | None = None  # replaces Claude Code's default system prompt
    effort: str | None = None         # low / medium / high / xhigh / max
    lite: bool = False                # add LITE_FLAGS


class ChatRequest(CliOptions):
    prompt: str
    session_id: str | None = None
    model: str | None = None


class StructuredRequest(CliOptions):
    prompt: str
    # 请求 JSON 中的字段名仍为 "schema"，避免遮蔽 BaseModel.schema
    json_schema: dict = Field(alias="schema")
    session_id: str | None = None
    model: str | None = None


# ================= Authentication =================

def authenticate(token):

    if API_KEY and token != f"Bearer {API_KEY}":
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key",
        )


# ================= Claude Code Driver =================

async def execute_claude(
    prompt,
    session_id=None,
    model=None,
    schema=None,
    options: CliOptions | None = None,
):

    command = [
        CLAUDE_BIN,
        "-p",
        "--output-format",
        "json",
    ]

    if session_id:
        command.extend([
            "--resume",
            session_id,
        ])

    if model:
        command.extend([
            "--model",
            model,
        ])

    if schema:
        command.extend([
            "--json-schema",
            json.dumps(schema),
        ])

    if options:
        if options.system_prompt:
            command.extend(["--system-prompt", options.system_prompt])
        if options.effort:
            command.extend(["--effort", options.effort])
        if options.lite:
            command.extend(LITE_FLAGS)

    async with semaphore:

        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(
                    input=prompt.encode("utf-8")
                ),
                timeout=CLAUDE_TIMEOUT,
            )

        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()

            raise HTTPException(
                status_code=504,
                detail="Claude Code timeout",
            )

    # CLI 失败时，错误信息可能在 stdout 的 JSON 里，而 stderr 为空
    try:
        result = json.loads(
            stdout.decode("utf-8", errors="replace")
        )
    except json.JSONDecodeError:
        result = None

    if not isinstance(result, dict):
        result = None

    if process.returncode != 0 or (result and result.get("is_error")):
        detail = stderr.decode("utf-8", errors="replace").strip()

        if result:
            errors = "; ".join(map(str, result.get("errors") or []))
            detail = result.get("result") or errors or detail

        raise HTTPException(
            status_code=502,
            detail=detail or f"Claude Code exited with code {process.returncode}",
        )

    if result is None:
        raise HTTPException(
            status_code=502,
            detail="Invalid Claude Code JSON response",
        )

    return {
        "content": result.get("result"),
        "session_id": result.get("session_id"),
        "structured_output": result.get("structured_output"),
        "usage": result.get("usage"),
    }


# ================= Sessions =================

def record_session(session_id):

    if not session_id:
        return

    now = time.time()
    session = sessions.setdefault(session_id, {"created_at": now})
    session["last_used"] = now


# ================= API =================

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "mode": "claude-code",
        "cli": CLAUDE_BIN,
    }


@app.post("/claude/chat")
async def chat(
    request: ChatRequest,
    authorization: str | None = Header(default=None),
):

    authenticate(authorization)

    result = await execute_claude(
        prompt=request.prompt,
        session_id=request.session_id,
        model=request.model,
        options=request,
    )

    record_session(result["session_id"])

    return {
        "success": True,
        **result,
    }


@app.post("/claude/chat/structured")
async def structured_chat(
    request: StructuredRequest,
    authorization: str | None = Header(default=None),
):

    authenticate(authorization)

    result = await execute_claude(
        prompt=request.prompt,
        session_id=request.session_id,
        model=request.model,
        schema=request.json_schema,
        options=request,
    )

    record_session(result["session_id"])

    return {
        "success": True,
        **result,
    }


@app.get("/claude/sessions")
async def list_sessions(
    authorization: str | None = Header(default=None),
):

    authenticate(authorization)

    return {
        "sessions": sessions,
        "count": len(sessions),
    }


# ================= Startup =================

if __name__ == "__main__":

    import uvicorn

    print("Claude Code Native Adapter")
    print(f"CLI: {CLAUDE_BIN}")
    print(f"URL: http://{HOST}:{PORT}")
    print(f"Auth: {'Bearer token (ADAPTER_API_KEY)' if API_KEY else 'none'}")

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        workers=1,
    )
