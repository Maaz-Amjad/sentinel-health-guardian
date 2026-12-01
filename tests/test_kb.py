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

    def __init__(self, dim: int = 64, model_name: str | None = None) -> None:
        self.calls, self.dim = 0, dim
        if model_name:
            self.model_name = model_name

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), self.dim))
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, sum(map(ord, word)) % self.dim] += 1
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


def build(tmp_path: Path, embedder: BagEmbedder) -> KnowledgeBase:
    folder = tmp_path / "kb"
    folder.mkdir(exist_ok=True)
    (folder / "demo.md").write_text(GOOD, encoding="utf-8")
    return KnowledgeBase(folder, COMMANDS, embedder, cache=tmp_path / "emb.npz")


def test_a_different_model_does_not_reuse_the_cache(tmp_path: Path) -> None:
    build(tmp_path, BagEmbedder(model_name="model-a"))
    other = BagEmbedder(model_name="model-b")
    build(tmp_path, other)
    assert other.calls == 1


def test_a_cache_of_the_wrong_width_is_rebuilt(tmp_path: Path) -> None:
    build(tmp_path, BagEmbedder(dim=8))
    kb = build(tmp_path, BagEmbedder(dim=64))              # no model name: only the width differs
    assert kb.search("the disk is full", k=2)[0]["id"] == "demo#symptoms"


@pytest.mark.parametrize("damage", [b"", b"not a zip file at all", None])
def test_a_damaged_cache_is_rebuilt_not_fatal(tmp_path: Path, damage) -> None:
    build(tmp_path, BagEmbedder())
    cache = tmp_path / "emb.npz"
    cache.write_bytes(cache.read_bytes()[:40] if damage is None else damage)
    embedder = BagEmbedder()
    kb = build(tmp_path, embedder)
    assert embedder.calls == 1 and kb.search("disk", k=1)           # re-embedded once, then usable
    assert build(tmp_path, BagEmbedder()).embedder.calls == 0     # and the rebuilt cache is good


def test_concurrent_builders_leave_one_good_cache(tmp_path: Path) -> None:
    import threading

    errors: list[Exception] = []
    build(tmp_path, BagEmbedder())
    (tmp_path / "emb.npz").unlink()                  # start without a cache, runbook file in place

    def work() -> None:
        try:
            for _ in range(5):
                KnowledgeBase(tmp_path / "kb", COMMANDS, BagEmbedder(), cache=tmp_path / "emb.npz"
                              ).search("disk", k=1)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and [p.name for p in tmp_path.iterdir() if p.is_file()] == ["emb.npz"]
    assert build(tmp_path, BagEmbedder()).embedder.calls == 0


@pytest.mark.parametrize("text, message", [
    (GOOD.replace("id: demo", "id: [1, 2]"), "id"),
    (GOOD.replace("id: demo", "id: 7"), "id"),
    (GOOD.replace("commands: [rotate_logs]", "commands: rotate_logs"), "commands"),
    (GOOD.replace('  - {log: "disk"}', "  - just text"), "bad signal"),
    (GOOD.replace("## Remediation", "## Symptoms"), "duplicate section"),
    (GOOD + "x" * 200_000, "too large"),
])
def test_odd_front_matter_is_a_knowledge_base_error(text: str, message: str) -> None:
    with pytest.raises(KnowledgeBaseError, match=message):
        parse_runbook(text, "x.md", COMMANDS)


def test_test_split_phrases_are_not_in_the_runbooks() -> None:
    """Wording used by the test scenarios must not be copied into the runbooks."""
    from src.data import FAULT_MESSAGES

    text = " ".join(r.read_text(encoding="utf-8").lower() for r in (ROOT / "kb").glob("*.md"))
    leaked = [m for by_split in FAULT_MESSAGES.values() for m in by_split["test"]
              for phrase in re.findall(r"[a-z][a-z ]{9,}[a-z]", m.lower()) if phrase in text]
    assert leaked == []

    def grams(words: list[str], size: int = 3) -> set[str]:
        return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}

    shared = grams(re.findall(r"[a-z0-9]+", text)) & {
        g for by_split in FAULT_MESSAGES.values() for m in by_split["test"]
        for g in grams(re.findall(r"[a-z0-9]+", m.lower()))}
    assert shared == set(), f"three-word sequences shared with test wording: {sorted(shared)}"
    for phrase in ("too many clients", "enospc", "unrotated", "hit ratio collapsed",
                   "valid sessions are rejected"):
        assert phrase not in text
