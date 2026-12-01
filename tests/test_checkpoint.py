"""The file checkpointer: state survives a restart, files stay inside their folder."""

import operator
from pathlib import Path
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from src.checkpoint import CheckpointError, TextFileCheckpointSaver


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


def path_of(folder: Path, thread: str = "INC-1") -> Path:
    return TextFileCheckpointSaver(folder)._path(thread)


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
    assert sorted(p.name for p in tmp_path.glob("*.txt")) == sorted(
        [path_of(tmp_path, "INC-1").name, path_of(tmp_path, "INC-2").name])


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


def test_a_damaged_file_is_an_error_not_a_fresh_start(tmp_path: Path) -> None:
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config())
    path_of(tmp_path).write_text('{"thread_id": "INC-1", "namespaces": {"": {"check', encoding="utf-8")
    with pytest.raises(CheckpointError):            # it must not look like a fresh incident
        graph.get_state(config())
    with pytest.raises(CheckpointError):
        graph.invoke(None, config())


@pytest.mark.parametrize("content", ["{}", '{"thread_id": "INC-1"}', '{"namespaces": {"": {}}}',
                                     '{"namespaces": {"": {"checkpoints": {}, "blobs": {}, "writes": {"x": {}}}}}'])
def test_a_file_with_no_checkpoints_is_damaged_not_a_new_incident(tmp_path: Path, content: str) -> None:
    graph = build(tmp_path)
    path_of(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    path_of(tmp_path).write_text(content, encoding="utf-8")
    with pytest.raises(CheckpointError):
        graph.get_state(config())


def test_history_and_deletion(tmp_path: Path) -> None:
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config())
    graph.invoke(None, config())
    history = list(graph.get_state_history(config()))
    assert len(history) >= 3 and history[0].values["steps"] == ["one", "two"]
    TextFileCheckpointSaver(tmp_path).delete_thread("INC-1")
    assert not path_of(tmp_path).exists() and graph.get_state(config()).values == {}


@pytest.mark.parametrize("first, second", [
    ("INC/1", "INC_1"), ("a b", "a_b"), ("INC-1", "inc-1".upper() + "."), ("x" * 150 + "a", "x" * 150 + "b"),
    ("", "thread"), ("con", "_con"),
])
def test_different_incident_ids_never_share_a_file(tmp_path: Path, first: str, second: str) -> None:
    assert path_of(tmp_path, first) != path_of(tmp_path, second)
    graph = build(tmp_path)
    graph.invoke({"steps": []}, config(first))
    assert graph.get_state(config(second)).values == {}        # the other id starts empty
    assert graph.get_state(config(first)).values["steps"] == ["one"]
    assert path_of(tmp_path, first) == path_of(tmp_path, first)
