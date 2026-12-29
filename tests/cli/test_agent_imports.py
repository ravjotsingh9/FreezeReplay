"""An agent's folder stays on sys.path after loading, so the agent can import its own modules at any time."""

from __future__ import annotations

import pickle
import sys
import threading
from pathlib import Path

import pytest

from freezereplay.agent_config import load_consumer_callable

CONFIG = {"entry_point": "agent.py", "callable": "run_agent"}


def _load(folder: Path, **files: str):
    folder.mkdir(exist_ok=True)
    for name, text in files.items():
        (folder / f"{name}.py").write_text(text, encoding="utf-8")
    return load_consumer_callable(folder / "freezereplay.agent.yaml", CONFIG)


@pytest.fixture(autouse=True)
def _same_imports_after_the_test():
    path, modules = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def test_sibling_imports_work_at_load_in_the_call_and_in_a_later_thread(tmp_path: Path) -> None:
    run_agent = _load(
        tmp_path,
        agent=(
            "import threading\n"
            "import tg_at_load\n"
            "returned = threading.Event()\n"
            "answers = [tg_at_load.X]\n"
            "def _later():\n"
            "    returned.wait(10)\n"
            "    import tg_in_thread\n"
            "    answers.append(tg_in_thread.X)\n"
            "def run_agent():\n"
            "    import tg_in_call\n"
            "    answers.append(tg_in_call.X)\n"
            "    thread = threading.Thread(target=_later)\n"
            "    thread.start()\n"
            "    return thread, returned, answers\n"
        ),
        tg_at_load="X = 'load'\n",
        tg_in_call="X = 'call'\n",
        tg_in_thread="X = 'thread'\n",
    )
    thread, returned, answers = run_agent()
    assert isinstance(returned, threading.Event)
    returned.set()
    thread.join(10)
    assert answers == ["load", "call", "thread"]


def test_a_second_load_does_not_add_the_folder_again(tmp_path: Path) -> None:
    entries = list(sys.path)
    _load(tmp_path, agent="def run_agent(): pass\n")
    _load(tmp_path)
    assert sys.path == [str(tmp_path.resolve()), *entries]


def test_agents_with_the_same_file_name_can_both_be_pickled(tmp_path: Path) -> None:
    first = _load(tmp_path / "a", agent="def run_agent(): return 'a'\n")
    second = _load(tmp_path / "b", agent="def run_agent(): return 'b'\n")
    assert pickle.loads(pickle.dumps(first)) is first
    assert pickle.loads(pickle.dumps(second)) is second
