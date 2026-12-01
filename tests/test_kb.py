"""Runbook loading, BM25, hybrid search and the embedding cache (fake embedder)."""

import re
from pathlib import Path

import numpy as np
import pytest

from src import ROOT, load_config
from src.kb import BM25, KnowledgeBase, KnowledgeBaseError, load_runbooks, parse_runbook

COMMANDS = set(load_config()["policy"]["commands"])
GOOD = """---
id: demo
title: Demo
category: demo_fault
commands: [rotate_logs]
signals:
  - {metric: disk_usage_percent, op: ">=", value: 90}
  - {log: "disk"}
---

## Symptoms
The disk is full.

## Remediation
Run rotate_logs.
"""


class BagEmbedder:
    """Words hashed into 64 buckets: similar words, similar vectors. Counts the calls."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), 64))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, sum(map(ord, word)) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_parse_and_passage_ids() -> None:
    runbook = parse_runbook(GOOD, "demo.md", COMMANDS)
    assert (runbook.id, runbook.category, runbook.commands) == ("demo", "demo_fault", ("rotate_logs",))
    assert [p.id for p in runbook.passages] == ["demo#symptoms", "demo#remediation"]
    assert runbook.signals[0]["metric"] == "disk_usage_percent"


@pytest.mark.parametrize("text, message", [
    ("no front matter", "front matter"),
    (GOOD.replace("id: demo\n", ""), "missing id"),
    (GOOD.replace("[rotate_logs]", "[format_disk]"), "unknown commands"),
    (GOOD.replace('{log: "disk"}', "{oops: 1}"), "bad signal"),
    (GOOD.replace('op: ">="', 'op: "~"'), "bad signal"),
    (GOOD.split("## Symptoms")[0], "no sections"),
])
def test_malformed_runbooks_are_refused(text: str, message: str) -> None:
    with pytest.raises(KnowledgeBaseError, match=message):
        parse_runbook(text, "x.md", COMMANDS)


def test_the_real_runbooks_are_valid() -> None:
    runbooks = load_runbooks(ROOT / "kb", COMMANDS)
    assert len(runbooks) == 6 and len({r.category for r in runbooks}) == 6
    assert all(len(r.passages) >= 5 for r in runbooks)
    # no runbook may recommend a command the policy never lets through without one
    assert not {"drop_table", "system_reboot"} & {c for r in runbooks for c in r.commands}
    assert "kill_process" in next(r for r in runbooks if r.id == "runaway-process").commands


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(GOOD, encoding="utf-8")
    (tmp_path / "b.md").write_text(GOOD, encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="duplicate"):
        load_runbooks(tmp_path, COMMANDS)


def test_bm25_prefers_rare_matching_words() -> None:
    bm25 = BM25(["the cat sat", "the dog barked loudly", "the the the"])
    scores = bm25.scores("dog barked")
    assert scores.argmax() == 1 and scores[2] == 0
    assert bm25.scores("unseen words").sum() == 0


def make_kb(tmp_path: Path, **kwargs) -> tuple[KnowledgeBase, BagEmbedder]:
    folder = tmp_path / "kb"
    folder.mkdir(exist_ok=True)
    (folder / "demo.md").write_text(GOOD, encoding="utf-8")
    (folder / "other.md").write_text(
        GOOD.replace("demo", "other").replace("The disk is full.", "Memory keeps growing.")
        .replace("rotate_logs", "clear_cache"), encoding="utf-8")
    embedder = BagEmbedder()
    return KnowledgeBase(folder, COMMANDS, embedder, cache=tmp_path / "emb.npz", **kwargs), embedder


def test_search_ranks_the_matching_passage_first(tmp_path: Path) -> None:
    kb, _ = make_kb(tmp_path)
    hits = kb.search("the disk is full", k=3)
    assert hits[0]["id"] == "demo#symptoms" and len(hits) == 3
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]
    assert set(hits[0]) >= {"id", "runbook", "text", "score", "dense", "bm25"}
    assert kb.search("   ") == []


def test_alpha_moves_between_lexical_and_dense(tmp_path: Path) -> None:
    kb, _ = make_kb(tmp_path, alpha=0.0)
    assert all(h["score"] == h["bm25"] for h in kb.search("memory keeps growing", k=2))
    (tmp_path / "again").mkdir()
    kb, _ = make_kb(tmp_path / "again", alpha=1.0)
    assert all(h["score"] == h["dense"] for h in kb.search("memory keeps growing", k=2))


def test_embeddings_are_cached_until_a_runbook_changes(tmp_path: Path) -> None:
    kb, embedder = make_kb(tmp_path)
    assert embedder.calls == 1
    _, second = make_kb(tmp_path)
    assert second.calls == 0                        # same files: loaded from the cache
    (tmp_path / "kb" / "demo.md").write_text(GOOD + "\n## Escalation\nCall someone.\n", encoding="utf-8")
    third = BagEmbedder()                           # the helper would rewrite demo.md, so build directly
    KnowledgeBase(tmp_path / "kb", COMMANDS, third, cache=tmp_path / "emb.npz")
    assert third.calls == 1                         # changed: re-embedded


def test_dev_scenarios_find_their_runbook_with_the_real_embedder() -> None:
    """Dev split only. Target: the right runbook in the top 3 for >= 90% of dev scenarios."""
    from src.embed import default_embedder
    from src.evaluate import run_retrieval
    from src.kb import build

    try:
        knowledge = build(embedder=default_embedder())
    except OSError:
        pytest.skip("embedding model not downloaded")
    rows = [r for r in run_retrieval("dev", load_config(), knowledge) if r["has_runbook"]]
    assert len(rows) == 7 and sum(r["hit_at_k"] for r in rows) / len(rows) >= 0.9
