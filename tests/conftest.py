import contextlib
import os
from datetime import datetime
from pathlib import Path

import pytest

from evals.case_logger import CaseLogger, RunRecorder

LOG_DIR = Path(__file__).resolve().parent.parent / "eval_logs"


@pytest.fixture(scope="session")
def run_recorder() -> RunRecorder:
    """每次执行生成一个 JSON：eval_logs/run_YYYYMMDD_HHMMSS.json。
    用 -n 并行时每个进程各写一个文件（带 _gw0 / _gw1 后缀），避免互相覆盖。"""
    worker = os.getenv("PYTEST_XDIST_WORKER")
    name = f"run_{datetime.now():%Y%m%d_%H%M%S}" + (f"_{worker}" if worker else "")
    return RunRecorder(LOG_DIR / f"{name}.json")


@pytest.fixture
def case_logger(request, run_recorder) -> CaseLogger:
    capman = request.config.pluginmanager.getplugin("capturemanager")
    unsuspend = capman.global_and_fixture_disabled if capman else contextlib.nullcontext
    return CaseLogger(unsuspend=unsuspend, recorder=run_recorder)
