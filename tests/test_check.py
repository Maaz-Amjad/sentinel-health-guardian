"""The secret scan finds keys without printing them. Fake keys are built at run time."""

import subprocess
from pathlib import Path

from scripts.check import scan

FAKE = "AIza" + "a1" * 18


def make_repo(root: Path, files: dict[str, str]) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_clean_repo(tmp_path: Path) -> None:
    assert scan(make_repo(tmp_path, {"a.py": "GEMINI_API_KEY=\n"})) == []


def test_finds_key_and_env_file_without_echoing_the_value(tmp_path: Path) -> None:
    findings = scan(make_repo(tmp_path, {"a.py": f"x = 1\nk = '{FAKE}'\n", ".env": "A=1\n"}))
    assert any(f.startswith("a.py:2:") for f in findings)
    assert any(f.startswith(".env:") for f in findings)
    assert not any(FAKE in f for f in findings)


def test_ignored_files_are_not_scanned(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {".gitignore": "secret.txt\n", "secret.txt": FAKE})
    assert scan(repo) == []
