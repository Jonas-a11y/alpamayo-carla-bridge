import ast
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


def runner(filename, report, output):
    path = Path(__file__).parents[1] / "notebooks" / filename
    setup = next(cell for cell in json.loads(path.read_text())["cells"] if cell["id"] == "setup")
    function = next(node for node in ast.parse("".join(setup["source"])).body
                    if isinstance(node, ast.FunctionDef) and node.name == "run_check")
    scope = dict(os=os, subprocess=subprocess, time=time, REPORT=report, RESULTS={},
                 HF_TOKEN="test-token", print=partial(print, file=output))
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<Colab runner>", "exec"), scope)
    return scope


@pytest.mark.parametrize("filename,required", [("carla_colab.ipynb", False),
                                              ("alpamayo_colab.ipynb", True)])
def test_output_and_redacted_log_are_visible_before_worker_finishes(tmp_path, filename, required):
    output = StringIO()
    scope = runner(filename, tmp_path, output)
    release = tmp_path / "release"
    script = """import os,sys,time
from pathlib import Path
print('ready test-token')
print('stderr progress', file=sys.stderr, flush=True)
while not Path(sys.argv[1]).exists(): time.sleep(0.01)
raise SystemExit(7)
"""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(scope["run_check"], "stream", [sys.executable, "-c", script, str(release)],
                                 required=required)
        try:
            deadline = time.monotonic() + 5
            while "stderr progress" not in output.getvalue() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert "ready [redacted]" in output.getvalue()
            assert not future.done()
            assert "stderr progress" in (tmp_path / "stream.log").read_text()
            assert "test-token" not in output.getvalue()
        finally:
            release.touch()
        if required:
            with pytest.raises(RuntimeError, match="stream"):
                future.result(timeout=5)
        else:
            assert future.result(timeout=5).returncode == 7
    assert scope["RESULTS"]["stream"]["status"] == "FAILED"
    assert "test-token" not in (tmp_path / "stream.log").read_text()


def test_silent_worker_emits_status_and_keyboard_interrupt_stops_worker(tmp_path, monkeypatch):
    import queue

    # Shorten only the test's wait for a quiet pipe; the notebook interval stays 10 s.
    class FastQueue(queue.Queue):
        def get(self, block=True, timeout=None):
            return super().get(block=block, timeout=0.05 if timeout is not None else None)

    monkeypatch.setattr(queue, "Queue", FastQueue)
    output = StringIO()
    scope = runner("alpamayo_colab.ipynb", tmp_path, output)
    stopped = tmp_path / "stopped"
    ready = tmp_path / "ready"
    script = """import signal,sys,time
from pathlib import Path
def stop(*_):
    Path(sys.argv[1]).touch()
    raise SystemExit(0)
signal.signal(signal.SIGINT, stop)
Path(sys.argv[2]).touch()
time.sleep(60)
"""

    def interrupt_after_status(*args, **kwargs):
        print(*args, file=output, **kwargs)
        if "Noch aktiv" in output.getvalue() and ready.exists():
            raise KeyboardInterrupt

    scope["print"] = interrupt_after_status
    with pytest.raises(KeyboardInterrupt):
        scope["run_check"]("quiet", [sys.executable, "-c", script, str(stopped), str(ready)])
    assert "[quiet] Noch aktiv" in output.getvalue()
    assert stopped.exists()
