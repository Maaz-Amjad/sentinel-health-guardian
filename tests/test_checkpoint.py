"""The file checkpointer: state survives a restart, files stay inside their folder."""

import operator
from pathlib import Path
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from src.checkpoint import TextFileCheckpointSaver


class State(TypedDict, total=False):
    steps: Annotated[list[str], operator.add]
    value: int


def build(folder: Path):
    graph = StateGraph(State)
    graph.add_node("one", lambda s: {"steps": ["one"], "value": 1})
    graph.add_node("two", lambda s: {"steps": ["two"], "value": s["value"] + 1})
    graph.add_edge(START, "one")
    graph.add_edge("one", "two")
    graph.add_edge("two", END)
    return graph.compile(checkpointer=TextFileCheckpointSaver(folder), interrupt_before=["two"])


def config(thread: str = "INC-1") -> dict:
    return {"configurable": {"thread_id": thread}}


def test_a_new_graph_object_resumes_from_the_file(tmp_path: Path) -> None:
    first = build(tmp_path)
    assert first.invoke({"steps": []}, config())["steps"] == ["one"]
    assert first.get_state(config()).next == ("two",)
    second = build(tmp_path)                       # as after a restart: nothing but the folder is shared
    assert second.get_state(config()).next == ("two",)
    assert second.invoke(None, config()) == {"steps": ["one", "two"], "value": 2}
    assert second.get_state(config()).next == ()


def test_threads_do_not_mix(tmp_path: Path) -> None:
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config("INC-1"))
    assert graph.get_state(config("INC-2")).values == {}
    graph.invoke({"steps": []}, config("INC-2"))
    assert sorted(p.name for p in tmp_path.glob("*.txt")) == ["INC-1.txt", "INC-2.txt"]


@pytest.mark.parametrize("thread", ["../../evil", "..\\..\\evil", "a/b", "x" * 500, "", "con:"])
def test_odd_thread_ids_stay_inside_the_folder(tmp_path: Path, thread: str) -> None:
    folder = tmp_path / "checkpoints"
    build(folder).invoke({"steps": []}, config(thread))
    written = list(tmp_path.rglob("*.txt"))
    assert written and all(p.parent == folder for p in written)
    assert all(len(p.name) <= 104 for p in written)


def test_writes_are_atomic_and_leave_no_temporary_files(tmp_path: Path) -> None:
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config())
    graph.invoke(None, config())
    assert [p.suffix for p in tmp_path.iterdir()] == [".txt"]


def test_a_damaged_file_is_treated_as_no_incident(tmp_path: Path) -> None:
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config())
    (tmp_path / "INC-1.txt").write_text('{"thread_id": "INC-1", "namespaces": {"": {"check', encoding="utf-8")
    assert graph.get_state(config()).values == {}


def test_history_and_deletion(tmp_path: Path) -> None:
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config())
    graph.invoke(None, config())
    history = list(graph.get_state_history(config()))
    assert len(history) >= 3 and history[0].values["steps"] == ["one", "two"]
    TextFileCheckpointSaver(tmp_path).delete_thread("INC-1")
    assert not (tmp_path / "INC-1.txt").exists() and graph.get_state(config()).values == {}
