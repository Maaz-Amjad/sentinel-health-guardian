"""LangGraph checkpointer that keeps each incident's state in one text file.

Adapted from the course Lecture 4 solution. Nothing is kept in memory between calls, so an
incident survives a restart and can be resumed from its last step. Files go under
artifacts/checkpoints and are written by temporary file and rename. State holds no credentials:
approval tokens never enter the graph state.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (WRITES_IDX_MAP, BaseCheckpointSaver, ChannelVersions, Checkpoint,
                                       CheckpointMetadata, CheckpointTuple, get_checkpoint_id,
                                       get_checkpoint_metadata)

from src import ROOT, load_config


class CheckpointError(RuntimeError):
    """A checkpoint file exists but cannot be read. The incident must not start over as if it were new."""


def _safe_name(thread_id: str) -> str:
    """A readable prefix plus a hash of the exact id, so two different ids never share a file (and
    names like `con` that Windows reserves cannot occur)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", thread_id).strip("._") or "thread"
    digest = hashlib.sha256(thread_id.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    return f"{cleaned[:60]}-{digest}.txt"


# LangGraph saves a checkpoint and its pending writes from different threads. Each save reads the
# whole file, changes it and writes it back, so saves must not overlap. (One process only: the
# API runs the loop in a single process.)
_SAVE_LOCK = threading.RLock()


def _replace(source: str, target: Path, attempts: int = 20, delay: float = 0.05) -> None:
    """os.replace, retried: on Windows a virus scanner or indexer can hold a new file for a moment
    and make the rename fail with "access denied"."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def _encode(pair: tuple[str, bytes]) -> list[str]:
    return [pair[0], base64.b64encode(pair[1]).decode("ascii")]


def _decode(pair: list[str] | tuple[str, str]) -> tuple[str, bytes]:
    return pair[0], base64.b64decode(pair[1].encode("ascii"))


class TextFileCheckpointSaver(BaseCheckpointSaver):
    """One UTF-8 text file per thread_id."""

    def __init__(self, folder: Path | None = None) -> None:
        super().__init__()
        self.folder = folder or ROOT / load_config()["loop"]["checkpoint_dir"]

    # ---- files ---------------------------------------------------------------
    def _path(self, thread_id: str) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        return self.folder / _safe_name(thread_id)

    def _read(self, thread_id: str) -> dict[str, Any]:
        return self._read_path(self._path(thread_id), thread_id)

    @staticmethod
    def _read_path(path: Path, thread_id: str) -> dict[str, Any]:
        """The stored data, or empty if there is no file. A file that cannot be read is an error."""
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            if not isinstance(data, dict) or not isinstance(data.get("namespaces", {}), dict):
                raise ValueError("unexpected content")
            if path.is_file() and not any(
                    isinstance(ns, dict) and ns.get("checkpoints") for ns in data.get("namespaces", {}).values()):
                raise ValueError("no checkpoints")      # a file is only created together with a checkpoint
        except (OSError, ValueError):
            raise CheckpointError(f"the checkpoint file of incident {thread_id!r} is damaged") from None
        data.setdefault("thread_id", thread_id)
        data.setdefault("namespaces", {})
        return data

    def _write(self, thread_id: str, data: dict[str, Any]) -> None:
        path = self._path(thread_id)
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as f:
                f.write(json.dumps(data, indent=1, ensure_ascii=True) + "\n")
            _replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @staticmethod
    def _bucket(data: dict[str, Any], namespace: str) -> dict[str, Any]:
        return data["namespaces"].setdefault(namespace, {"checkpoints": {}, "blobs": {}, "writes": {}})

    # ---- reading -------------------------------------------------------------
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        namespace = config["configurable"].get("checkpoint_ns", "")
        bucket = self._read(thread_id)["namespaces"].get(namespace)
        if not bucket or not bucket.get("checkpoints"):
            return None
        checkpoints = bucket["checkpoints"]
        checkpoint_id = get_checkpoint_id(config)
        if checkpoint_id:
            saved = checkpoints.get(checkpoint_id)
            if not saved:
                return None
        else:
            checkpoint_id = max(checkpoints)
            saved = checkpoints[checkpoint_id]
            config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": namespace,
                                       "checkpoint_id": checkpoint_id}}
        checkpoint = self.serde.loads_typed(_decode(saved["checkpoint"]))
        metadata = self.serde.loads_typed(_decode(saved["metadata"]))
        values = {}
        for channel, version in checkpoint.get("channel_versions", {}).items():
            typed = bucket.get("blobs", {}).get(f"{channel}|{version}")
            if typed:
                kind, payload = _decode(typed)
                if kind != "empty":
                    values[channel] = self.serde.loads_typed((kind, payload))
        pending = [(w["task_id"], w["channel"], self.serde.loads_typed(_decode(w["value"])))
                   for w in bucket.get("writes", {}).get(checkpoint_id, {}).values()]
        parent = saved.get("parent")
        return CheckpointTuple(
            config=config, checkpoint={**checkpoint, "channel_values": values}, metadata=metadata,
            pending_writes=pending,
            parent_config={"configurable": {"thread_id": thread_id, "checkpoint_ns": namespace,
                                            "checkpoint_id": parent}} if parent else None)

    def list(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
             before: RunnableConfig | None = None, limit: int | None = None) -> Iterator[CheckpointTuple]:
        if config is None:        # every incident: the id is stored inside each file
            files = sorted(self.folder.glob("*.txt")) if self.folder.exists() else []
            threads = [self._read_path(p, "")["thread_id"] for p in files]
        else:
            threads = [config["configurable"]["thread_id"]]
        wanted_ns = config["configurable"].get("checkpoint_ns") if config else None
        wanted_id = get_checkpoint_id(config) if config else None
        before_id = get_checkpoint_id(before) if before else None
        produced = 0
        for thread_id in threads:
            for namespace, bucket in self._read(thread_id)["namespaces"].items():
                if wanted_ns is not None and namespace != wanted_ns:
                    continue
                for checkpoint_id in sorted(bucket.get("checkpoints", {}), reverse=True):
                    if (wanted_id and checkpoint_id != wanted_id) or (before_id and checkpoint_id >= before_id):
                        continue
                    if filter:
                        meta = self.serde.loads_typed(_decode(bucket["checkpoints"][checkpoint_id]["metadata"]))
                        if any(meta.get(k) != v for k, v in filter.items()):
                            continue
                    found = self.get_tuple({"configurable": {"thread_id": thread_id, "checkpoint_ns": namespace,
                                                             "checkpoint_id": checkpoint_id}})
                    if found is not None:
                        yield found
                        produced += 1
                        if limit is not None and produced >= limit:
                            return

    # ---- writing -------------------------------------------------------------
    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
            new_versions: ChannelVersions) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        namespace = config["configurable"].get("checkpoint_ns", "")
        stored = checkpoint.copy()
        values: dict[str, Any] = stored.pop("channel_values")  # type: ignore[misc]
        with _SAVE_LOCK:
            data = self._read(thread_id)
            bucket = self._bucket(data, namespace)
            for channel, version in new_versions.items():
                bucket["blobs"][f"{channel}|{version}"] = _encode(
                    self.serde.dumps_typed(values[channel]) if channel in values else ("empty", b""))
            bucket["checkpoints"][checkpoint["id"]] = {
                "checkpoint": _encode(self.serde.dumps_typed(stored)),
                "metadata": _encode(self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))),
                "parent": config["configurable"].get("checkpoint_id"),
            }
            self._write(thread_id, data)
        return {"configurable": {"thread_id": thread_id, "checkpoint_ns": namespace,
                                 "checkpoint_id": checkpoint["id"]}}

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str,
                   task_path: str = "") -> None:
        thread_id = config["configurable"]["thread_id"]
        namespace = config["configurable"].get("checkpoint_ns", "")
        with _SAVE_LOCK:
            data = self._read(thread_id)
            bucket = self._bucket(data, namespace)
            slot = bucket.setdefault("writes", {}).setdefault(config["configurable"]["checkpoint_id"], {})
            for index, (channel, value) in enumerate(writes):
                mapped = WRITES_IDX_MAP.get(channel, index)
                key = f"{task_id}|{mapped}"
                if mapped >= 0 and key in slot:
                    continue
                slot[key] = {"task_id": task_id, "channel": channel, "task_path": task_path,
                             "value": _encode(self.serde.dumps_typed(value))}
            self._write(thread_id, data)

    def delete_thread(self, thread_id: str) -> None:
        with _SAVE_LOCK:
            self._path(thread_id).unlink(missing_ok=True)

    # ---- async: the same, on the files ----------------------------------------
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(self, config: RunnableConfig | None, *, filter: dict[str, Any] | None = None,
                    before: RunnableConfig | None = None, limit: int | None = None
                    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
                   new_versions: ChannelVersions) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str,
                          task_path: str = "") -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)
