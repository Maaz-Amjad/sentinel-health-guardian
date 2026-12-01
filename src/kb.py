"""Runbook knowledge base. Server side.

Runbooks are Markdown files with YAML front matter. Each "## " section is one passage.
Search is hybrid: BM25 (written here) plus cosine similarity over local BGE embeddings in FAISS.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src import ROOT, load_config

REQUIRED = ("id", "title", "category", "commands", "signals")
TOKEN = re.compile(r"[a-z0-9]+")
ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
MAX_FILE_BYTES = 100_000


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
    if len(text) > MAX_FILE_BYTES:
        raise KnowledgeBaseError(f"{source}: file too large")
    match = re.match(r"---\n(.*?)\n---\n(.*)", text.replace("\r\n", "\n"), re.DOTALL)
    if not match:
        raise KnowledgeBaseError(f"{source}: missing front matter")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        raise KnowledgeBaseError(f"{source}: front matter is not valid YAML") from None
    if not isinstance(meta, dict):
        raise KnowledgeBaseError(f"{source}: front matter must be a mapping")
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing:
        raise KnowledgeBaseError(f"{source}: missing {', '.join(missing)}")
    if not isinstance(meta["id"], str) or not ID.fullmatch(meta["id"]):
        raise KnowledgeBaseError(f"{source}: id must be lowercase letters, digits, - or _")
    for key in ("title", "category"):
        if not isinstance(meta[key], str):
            raise KnowledgeBaseError(f"{source}: {key} must be text")
    if not isinstance(meta["commands"], list) or not all(isinstance(c, str) for c in meta["commands"]):
        raise KnowledgeBaseError(f"{source}: commands must be a list of names")
    unknown = set(meta["commands"]) - valid_commands
    if unknown:
        raise KnowledgeBaseError(f"{source}: unknown commands {sorted(unknown)}")
    if not isinstance(meta["signals"], list):
        raise KnowledgeBaseError(f"{source}: signals must be a list")
    for signal in meta["signals"]:
        if not isinstance(signal, dict):
            raise KnowledgeBaseError(f"{source}: bad signal {signal!r}")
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
    if len({p.id for p in passages}) != len(passages):
        raise KnowledgeBaseError(f"{source}: duplicate section headings")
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
        self.texts = [f"{p.title}. {p.section}. {p.text}" for p in self.passages]
        self.cache = cache
        self.bm25 = BM25(self.texts)
        self.index = self._index(use_cache=True)

    def _digest(self) -> str:
        name = str(getattr(self.embedder, "model_name", ""))
        return hashlib.sha256((name + "\n" + "\n".join(self.texts)).encode("utf-8")).hexdigest()

    def _load_cached(self, digest: str) -> np.ndarray | None:
        """Cached vectors for exactly these passages and this model, or None. Any problem with
        the file means "rebuild", never an error."""
        try:
            if self.cache is None or not self.cache.is_file():
                return None
            with np.load(self.cache, allow_pickle=False) as saved:    # closed again: Windows cannot
                vectors, found = saved["vectors"], str(saved["digest"])    # replace an open file
            if found != digest or vectors.ndim != 2 or vectors.shape[0] != len(self.texts):
                return None
            return vectors.astype(np.float32)
        except Exception:  # noqa: BLE001 - truncated, foreign or unreadable file
            return None

    def _save(self, digest: str, vectors: np.ndarray) -> None:
        """Write to a temporary file and rename it, so a reader never sees a half-written cache."""
        if self.cache is None:
            return
        temporary = None
        try:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=self.cache.parent, suffix=".tmp")
            with os.fdopen(handle, "wb") as f:
                np.savez(f, digest=digest, vectors=vectors)
            os.replace(temporary, self.cache)
        except OSError:
            pass                                   # the cache is only an optimisation
        finally:
            if temporary and os.path.exists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def _index(self, use_cache: bool):
        import faiss

        digest = self._digest()
        vectors = self._load_cached(digest) if use_cache else None
        if vectors is None:
            vectors = self.embedder.encode(self.texts).astype(np.float32)
            self._save(digest, vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        return index

    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Top passages by hybrid score. Each result carries its scores; none is invented."""
        if not query.strip() or not self.passages:
            return []
        vector = self.embedder.encode([self.query_prefix + query]).astype(np.float32)
        if vector.shape[1] != self.index.d:        # vectors from another model: embed again
            self.index = self._index(use_cache=False)
        similarity, order = self.index.search(vector, len(self.passages))
        dense = np.zeros(len(self.passages))
        dense[order[0]] = similarity[0]
        lexical = self.bm25.scores(query)
        lexical = lexical / lexical.max() if lexical.max() > 0 else lexical
        score = self.alpha * dense + (1 - self.alpha) * lexical
        top = np.argsort(-score, kind="stable")[: max(1, k)]
        return [{"id": self.passages[i].id, "runbook": self.passages[i].runbook,
                 "title": self.passages[i].title, "category": self.passages[i].category,
                 "commands": list(self.by_id[self.passages[i].runbook].commands),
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
