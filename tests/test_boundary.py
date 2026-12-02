"""Agent code may not reach data or commands except through the MCP protocol.

The check follows project imports, including indirect ones, by reading the source.
"""

import ast
from pathlib import Path

import pytest

from src import ROOT

# Every module under src/, app/ and mcp_server/ belongs to exactly one group.
SERVER_SIDE = {"app.admin", "src.data", "src.db", "src.nl2sql", "src.sqlguard", "src.kb", "src.embed",
               "src.policy", "src.simulator", "src.evaluate"}                       # plus all of mcp_server
AGENT_SIDE = {"src.graph", "src.chat", "src.postmortem", "src.agents", "src.monitor",
              "src.diagnose", "src.remediate", "src.state", "src.checkpoint", "src.gateway", "src.chat", "app.api"}
SHARED = {"src", "src.llm", "src.observability", "src.grounding", "src.approval", "src.tracing", "app", "app.security"}
COMPOSITION = {"app.main"}      # wires both sides together at startup; no agent imports it             # agent code may import these
FORBIDDEN_EXTERNAL = {"sqlite3", "_sqlite3",          # data
                      "subprocess",                    # commands
                      "importlib", "runpy"}            # ways around this check
FORBIDDEN_CALLS = {"exec", "eval", "__import__"}
OS_COMMANDS = ("system", "popen", "exec", "spawn", "startfile", "posix_spawn")


def module_file(root: Path, name: str) -> Path | None:
    base = root.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def banned_uses(tree: ast.AST) -> set[str]:
    """Things agent code may not do, whatever it imports."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            found.add(f"call {node.func.id}()")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "os" and node.attr.startswith(OS_COMMANDS):
                found.add(f"use os.{node.attr}")
            if node.value.id == "sys" and node.attr == "modules":
                found.add("use sys.modules")
        elif isinstance(node, ast.ImportFrom) and node.module in ("os", "sys"):
            found.update(f"import {node.module}.{a.name}" for a in node.names
                         if a.name == "modules" or a.name.startswith(OS_COMMANDS))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.endswith(".db") or "system_telemetry" in node.value and "\n" not in node.value:
                found.add(f"name a database file '{node.value}'")
    return found


def imports_of(root: Path, name: str) -> set[str]:
    """Names imported by a module, including the parent packages Python runs first."""
    path = module_file(root, name)
    found: set[str] = set()
    package = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            found.add(module)
            found.update(f"{module}.{a.name}" for a in node.names
                         if module_file(root, f"{module}.{a.name}"))
    for module in list(found):
        parts = module.split(".")
        found.update(".".join(parts[:i]) for i in range(1, len(parts))
                     if module_file(root, ".".join(parts[:i])))
    return found


def violations(root: Path, start: str) -> list[str]:
    """Chains from `start` to something agent code may not use. A static check: it stops
    mistakes and ordinary shortcuts, not code written to hide from it."""
    bad: list[str] = []
    seen: set[str] = {start}
    queue = [(start, [start])]
    while queue:
        name, chain = queue.pop()
        tree = ast.parse(module_file(root, name).read_text(encoding="utf-8"))
        bad += [" -> ".join([*chain, use]) for use in sorted(banned_uses(tree))]
        for imported in sorted(imports_of(root, name)):
            path = " -> ".join([*chain, imported])
            if (imported in SERVER_SIDE or imported.split(".")[0] == "mcp_server"
                    or imported.split(".")[0] in FORBIDDEN_EXTERNAL):
                bad.append(path)
            elif module_file(root, imported) and imported not in seen:
                seen.add(imported)
                queue.append((imported, [*chain, imported]))
    return bad


def project_modules(root: Path) -> set[str]:
    names = set()
    for folder in ("src", "app", "mcp_server"):
        for path in (root / folder).rglob("*.py"):
            parts = path.relative_to(root).with_suffix("").parts
            names.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return names


def test_every_module_is_classified() -> None:
    unknown = {m for m in project_modules(ROOT)
               if m not in SERVER_SIDE | AGENT_SIDE | SHARED | COMPOSITION and m.split(".")[0] != "mcp_server"}
    assert not unknown, f"classify these modules: {sorted(unknown)}"
    assert not AGENT_SIDE & (SERVER_SIDE | SHARED)


@pytest.mark.parametrize("module", sorted(m for m in AGENT_SIDE | SHARED if module_file(ROOT, m)))
def test_agent_side_cannot_reach_data_or_commands(module: str) -> None:
    assert violations(ROOT, module) == []


def write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize("line", [
    "import src.db",
    "from src import db",
    "from src.db import run_select",
    "from . import db",
    "from .db import run_select",
    "from src import simulator",
    "import sqlite3",
    "from sqlite3 import connect",
    "from mcp_server.server import build_server",
    "import importlib\nimportlib.import_module('src.db')",
    "import importlib\nname = 'src.db'\nimportlib.import_module(name)",
    "def f():\n    __import__('sqlite3')",
    "from importlib import import_module as load\nload('src.db')",
    "import importlib\nimportlib.import_module('.db', 'src')",
    "import importlib.util\nimportlib.util.spec_from_file_location('x', 'src/db.py')",
    "import runpy\nrunpy.run_module('src.db')",
    "exec('import src.db')",
    "eval('1')",
    "import sys\nsys.modules['src.db']",
    "from sys import modules",
    "import _sqlite3",
    "import subprocess\nsubprocess.run(['x'])",
    "import os\nos.system('x')",
    "import os\nos.popen('x')",
    "import os\nos.spawnl(0, 'x')",
    "from os import system",
    "open('system_telemetry.db', 'rb')",
    "from src.sub import mod",
    "import src.sub.mod",
])
def test_the_check_catches(tmp_path: Path, line: str) -> None:
    root = write(tmp_path, {
        "src/__init__.py": "", "src/db.py": "", "src/simulator.py": "",
        "mcp_server/__init__.py": "", "mcp_server/server.py": "",
        "src/sub/__init__.py": "from src import db\n", "src/sub/mod.py": "",
        "src/graph.py": line + "\n",
    })
    assert violations(root, "src.graph")


def test_the_check_follows_indirect_imports(tmp_path: Path) -> None:
    root = write(tmp_path, {
        "src/__init__.py": "", "src/db.py": "",
        "src/graph.py": "from src import monitor\n",
        "src/monitor.py": "from src import helper\n",
        "src/helper.py": "from src.db import run_select\n",
    })
    assert violations(root, "src.graph") == ["src.graph -> src.monitor -> src.helper -> src.db"]


def test_the_check_allows_clean_code(tmp_path: Path) -> None:
    root = write(tmp_path, {
        "src/__init__.py": "", "src/llm.py": "import json\n",
        "src/graph.py": "from mcp import ClientSession\nfrom src.llm import LLMClient\n",
    })
    assert violations(root, "src.graph") == []
