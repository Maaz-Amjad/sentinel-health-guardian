"""The secret scan finds keys without printing them. Fake keys are built at run time."""

import subprocess
from pathlib import Path

import pytest

from scripts import check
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


@pytest.mark.parametrize("remove", [True, False])
def test_finds_key_that_is_staged_but_gone_from_disk(tmp_path: Path, remove: bool) -> None:
    repo = make_repo(tmp_path, {"a.py": f"k = '{FAKE}'\n"})
    subprocess.run(["git", "add", "a.py"], cwd=repo, check=True)
    if remove:
        (repo / "a.py").unlink()
    else:
        (repo / "a.py").write_text("k = ''\n", encoding="utf-8")
    assert any(f.startswith("a.py:1:") for f in scan(repo))


@pytest.mark.parametrize("files, argv, test_code, expected, tests_ran", [
    ({"a.py": "x = 1\n"}, [], 0, 0, True),
    ({"a.py": "x = 1\n"}, [], 5, 5, True),
    ({"a.py": "x = 1\n"}, ["--scan-only"], 5, 0, False),
    ({"a.py": f"k = '{FAKE}'\n"}, [], 0, 1, False),
])
def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict, argv: list,
              test_code: int, expected: int, tests_ran: bool) -> None:
    ran = []
    monkeypatch.setattr(check, "ROOT", make_repo(tmp_path, files))
    monkeypatch.setattr(check, "run_tests", lambda root: ran.append(root) or test_code)
    assert check.main(argv) == expected
    assert bool(ran) == tests_ran
