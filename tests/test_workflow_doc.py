"""docs/workflow.md must show the graph that src/graph.py really builds."""

import re

from src import ROOT, load_config
from src.graph import Deps, build_graph

DOC = (ROOT / "docs" / "workflow.md").read_text(encoding="utf-8")
ALIAS = {"start": "__start__", "done": "__end__"}


def first_diagram() -> str:
    return re.search(r"```mermaid\n(.*?)```", DOC, re.DOTALL).group(1)


def documented_edges() -> set[tuple[str, str]]:
    edges = set()
    for line in first_diagram().splitlines():
        match = re.match(r"\s*(\w+)(?:\(\(\w+\)\))?\s*-->(?:\|[^|]*\|)?\s*(\w+)", line)
        if match:
            a, b = (ALIAS.get(x, x) for x in match.groups())
            edges.add((a, b))
    return edges


def compiled_edges() -> set[tuple[str, str]]:
    graph = build_graph(Deps(None, None, load_config(), None), checkpointer=None)
    return {(e.source, e.target) for e in graph.get_graph().edges}


def test_the_documented_loop_is_the_compiled_loop() -> None:
    assert documented_edges() == compiled_edges()


def test_the_document_has_both_diagrams_and_says_the_data_is_synthetic() -> None:
    assert DOC.count("```mermaid") == 2 and "synthetic" in DOC.lower()
    for tool in ("get_system_logs", "execute_system_command", "query_knowledge_base", "query_database"):
        assert tool in DOC
