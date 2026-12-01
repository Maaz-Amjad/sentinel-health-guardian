"""Runbook knowledge base. Server side.

Runbooks are Markdown files with YAML front matter. Each "## " section is one passage.
Search is hybrid: BM25 (written here) plus cosine similarity over local BGE embeddings in FAISS.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src import ROOT, load_config

REQUIRED = ("id", "title", "category", "commands", "signals")
TOKEN = re.compile(r"[a-z0-9]+")


class KnowledgeBaseError(ValueError):
    """A runbook file is malformed."""


@dataclass(frozen=True)
class Passage:
    id: str          # runbook-id#section-slug
    runbook: str
    title: str
    category: str
    section: str
    text: str


@dataclass(frozen=True)
class Runbook:
    id: str
    title: str
    category: str
    commands: tuple[str, ...]
    signals: tuple[dict[str, Any], ...]
    passages: tuple[Passage, ...] = field(default=())


def _slug(heading: str) -> str:
    return "-".join(TOKEN.findall(heading.lower()))


def parse_runbook(text: str, source: str, valid_commands: set[str]) -> Runbook:
    match = re.match(r"---\n(.*?)\n---\n(.*)", text.replace("\r\n", "\n"), re.DOTALL)
    if not match:
        raise KnowledgeBaseError(f"{source}: missing front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing:
        raise KnowledgeBaseError(f"{source}: missing {', '.join(missing)}")
    unknown = set(meta["commands"]) - valid_commands
    if unknown:
        raise KnowledgeBaseError(f"{source}: unknown commands {sorted(unknown)}")
    for signal in meta["signals"]:
        metric = signal.get("metric") and signal.get("op") in (">=", ">", "<=", "<") and "value" in signal
        if not (metric or signal.get("log")):
            raise KnowledgeBaseError(f"{source}: bad signal {signal!r}")
    passages = []
    for block in re.split(r"^## ", match.group(2), flags=re.MULTILINE)[1:]:
        heading, _, body = block.partition("\n")
        if body.strip():
            passages.append(Passage(f"{meta['id']}#{_slug(heading)}", meta["id"], meta["title"],
                                    meta["category"], heading.strip(), body.strip()))
    if not passages:
        raise KnowledgeBaseError(f"{source}: no sections")
    return Runbook(meta["id"], meta["title"], meta["category"], tuple(meta["commands"]),
                   tuple(meta["signals"]), tuple(passages))


def load_runbooks(folder: Path, valid_commands: set[str]) -> list[Runbook]:
    runbooks = [parse_runbook(p.read_text(encoding="utf-8"), p.name, valid_commands)
                for p in sorted(folder.glob("*.md"))]
    ids = [r.id for r in runbooks]
    if len(set(ids)) != len(ids):
        raise KnowledgeBaseError("duplicate runbook ids")
    return runbooks


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over a list of documents."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(d)) for d in documents]
        self.lengths = np.array([sum(c.values()) for c in self.docs], dtype=float)
        self.average = self.lengths.mean() if len(documents) else 0.0
        frequency = Counter(t for doc in self.docs for t in doc)
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for term in set(tokens(query)):
            if term not in self.idf:
                continue
            for i, doc in enumerate(self.docs):
                count = doc.get(term, 0)
                if count:
                    norm = count + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                    out[i] += self.idf[term] * count * (self.k1 + 1) / norm
        return out


class KnowledgeBase:
    """Search over all passages of a folder of runbooks."""

    def __init__(self, folder: Path, valid_commands: set[str], embedder: Any, alpha: float = 0.5,
                 min_score: float = 0.35, query_prefix: str = "", cache: Path | None = None) -> None:
        self.runbooks = load_runbooks(folder, valid_commands)
        self.passages = [p for r in self.runbooks for p in r.passages]
        self.embedder, self.alpha, self.min_score = embedder, alpha, min_score
        self.query_prefix = query_prefix
        self.by_id = {r.id: r for r in self.runbooks}
        texts = [f"{p.title}. {p.section}. {p.text}" for p in self.passages]
        self.bm25 = BM25(texts)
        self.index = self._index(texts, cache)

    def _index(self, texts: list[str], cache: Path | None):
        import faiss

        digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
        vectors = None
        if cache is not None and cache.is_file():
            try:
                saved = np.load(cache, allow_pickle=False)
                if str(saved["digest"]) == digest:
                    vectors = saved["vectors"]
            except (OSError, ValueError, KeyError):
                vectors = None
        if vectors is None:
            vectors = self.embedder.encode(texts).astype(np.float32)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, digest=digest, vectors=vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        return index

    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Top passages by hybrid score. Each result carries its scores; none is invented."""
        if not query.strip() or not self.passages:
            return []
        vector = self.embedder.encode([self.query_prefix + query]).astype(np.float32)
        similarity, order = self.index.search(vector, len(self.passages))
        dense = np.zeros(len(self.passages))
        dense[order[0]] = similarity[0]
        lexical = self.bm25.scores(query)
        lexical = lexical / lexical.max() if lexical.max() > 0 else lexical
        score = self.alpha * dense + (1 - self.alpha) * lexical
        top = np.argsort(-score, kind="stable")[: max(1, k)]
        return [{"id": self.passages[i].id, "runbook": self.passages[i].runbook,
                 "title": self.passages[i].title, "category": self.passages[i].category,
                 "section": self.passages[i].section,
                 "text": self.passages[i].text, "score": round(float(score[i]), 4),
                 "dense": round(float(dense[i]), 4), "bm25": round(float(lexical[i]), 4)}
                for i in top]


def build(config: dict[str, Any] | None = None, root: Path = ROOT, embedder: Any = None) -> KnowledgeBase:
    config = config or load_config()
    retrieval = config["retrieval"]
    if embedder is None:
        from src.embed import default_embedder

        embedder = default_embedder()
    return KnowledgeBase(root / retrieval["kb_dir"], set(config["policy"]["commands"]), embedder,
                         retrieval["hybrid_alpha"], retrieval["min_score"], retrieval["query_prefix"],
                         root / retrieval["embedding_cache"])
