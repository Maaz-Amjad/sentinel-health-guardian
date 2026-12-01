"""One check command: secret scan, then the tests.

Run: python -m scripts.check        (--scan-only to skip the tests)
Scans every file git tracks or would add. Values found are never printed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from src import ROOT

KEY_NAMES = (
    r"(?:GEMINI_API_KEY|GOOGLE_API_KEY|LANGSMITH_API_KEY|LANGCHAIN_API_KEY|HF_TOKEN"
    r"|SENTINEL_API_KEYS|SENTINEL_APPROVER_KEY|SENTINEL_APPROVAL_SECRET)"
)
PATTERNS = {
    "Google API key": re.compile(r"AIza[0-9A-Za-z_\-]{30,}|\bAQ\.[0-9A-Za-z_\-]{30,}"),
    "LangSmith key": re.compile(r"lsv2_(?:pt|sk)_[0-9A-Za-z_]{20,}"),
    "Hugging Face token": re.compile(r"\bhf_[0-9A-Za-z]{30,}"),
    "assigned secret": re.compile(
        KEY_NAMES + r"[\"'\]]*\s*[=:]\s*[\"']?"
        r"(?:[0-9A-Za-z_\-]{20,}|(?=[A-Za-z_.\-]*[0-9])[0-9A-Za-z_.\-]{20,})"
    ),
}
MAX_BYTES = 2_000_000


def candidate_files(root: Path) -> list[str]:
    """Tracked files plus untracked ones that are not ignored."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    return sorted({name for name in out.split("\0") if name})


def versions(root: Path, name: str) -> list[str]:
    """The file's text on disk and in the git index (what a commit would take)."""
    texts = []
    path = root / name
    if path.is_file() and path.stat().st_size <= MAX_BYTES:
        texts.append(path.read_text(encoding="utf-8", errors="replace"))
    staged = subprocess.run(["git", "show", f":{name}"], cwd=root, capture_output=True)
    if staged.returncode == 0 and len(staged.stdout) <= MAX_BYTES:
        texts.append(staged.stdout.decode("utf-8", errors="replace"))
    return texts


def scan(root: Path) -> list[str]:
    """Findings as 'file:line: kind'."""
    findings: set[str] = set()
    for name in candidate_files(root):
        file_name = Path(name).name
        if file_name == ".env" or file_name.startswith(".env."):
            findings.add(f"{name}: environment file must not be committed")
            continue
        for text in versions(root, name):
            for number, line in enumerate(text.splitlines(), 1):
                findings.update(f"{name}:{number}: {kind}" for kind, p in PATTERNS.items() if p.search(line))
    return sorted(findings)


def run_tests(root: Path) -> int:
    return subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=root).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-only", action="store_true")
    args = parser.parse_args(argv)
    findings = scan(ROOT)
    for finding in findings:
        print(finding)
    print(f"secret scan: {len(candidate_files(ROOT))} files, {len(findings)} findings")
    if findings:
        return 1
    if args.scan_only:
        return 0
    return run_tests(ROOT)


if __name__ == "__main__":
    sys.exit(main())
