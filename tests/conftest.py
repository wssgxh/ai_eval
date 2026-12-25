import contextlib
import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from utils.case_logger import CaseLogger, RunRecorder
from api.chatbot_client import ChatbotClient
from mock_chatbot.client import MockChatbotClient
from utils.merge_logs import merge

LOG_DIR = Path(__file__).resolve().parent.parent / "eval_logs"


def _run_name(config) -> str:
    """One name per run. xdist workers get the controller's name, so all parts share it."""
    if not hasattr(config, "_eval_run_name"):
        workerinput = getattr(config, "workerinput", None)
        config._eval_run_name = (
            workerinput["eval_run_name"] if workerinput else f"run_{datetime.now():%Y%m%d_%H%M%S}"
        )
    return config._eval_run_name


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    # xdist hook, runs on the controller for each worker before it starts
    node.workerinput["eval_run_name"] = _run_name(node.config)


def pytest_sessionfinish(session):
    """With -n, merge the per-worker parts into eval_logs/<run>.json and remove the parts."""
    config = session.config
    if hasattr(config, "workerinput") or not hasattr(config, "_eval_run_name"):
        return  # a worker, or no run name was assigned
    name = config._eval_run_name
    parts = sorted(LOG_DIR.glob(f"{name}_gw*.json"))
    if not parts:
        return
    out = LOG_DIR / f"{name}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merge(parts, dedupe=False), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    for p in parts:
        p.unlink()


@pytest.fixture(scope="session")
def chatbot() -> ChatbotClient:
    """Client for the chatbot under test.

    CHATBOT_BASE_URL set → HTTP client for that API (e.g. the real chatbot).
    Otherwise → MockChatbotClient: same interface, answers in-process from the preset DB.
    """
    base_url = os.getenv("CHATBOT_BASE_URL")
    return ChatbotClient(base_url) if base_url else MockChatbotClient()


@pytest.fixture(scope="session")
def run_recorder(request) -> RunRecorder:
    """One JSON per run: eval_logs/run_YYYYMMDD_HHMMSS.json.
    With -n, each worker writes its own part (_gw0 / _gw1 suffix); they are merged when the run ends."""
    worker = os.getenv("PYTEST_XDIST_WORKER")
    name = _run_name(request.config) + (f"_{worker}" if worker else "")
    return RunRecorder(LOG_DIR / f"{name}.json")


@pytest.fixture
def case_logger(request, run_recorder) -> CaseLogger:
    capman = request.config.pluginmanager.getplugin("capturemanager")
    unsuspend = capman.global_and_fixture_disabled if capman else contextlib.nullcontext
    suite = request.module.__name__.rsplit(".", 1)[-1].removeprefix("test_")  # e.g. "tool_calls"
    return CaseLogger(unsuspend=unsuspend, recorder=run_recorder, suite=suite)
