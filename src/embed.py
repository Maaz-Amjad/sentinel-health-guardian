"""Local sentence embeddings (BGE-small). Never calls an API."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from src import load_config


class Embedder:
    """Unit-length vectors, so a dot product is the cosine similarity."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or load_config()["retrieval"]["embedding_model"]
        self._model = None

    def _load(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from sentence_transformers import SentenceTransformer

            try:   # use the downloaded copy without contacting the hub
                self._model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
            except OSError:
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._load().encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


@lru_cache(maxsize=1)
def default_embedder() -> Embedder:
    return Embedder()
