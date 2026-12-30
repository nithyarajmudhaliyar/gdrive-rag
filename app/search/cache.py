"""Sync-versioned TTL/LRU cache for grounded RAG answers."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any

from app.search.base import MetadataFilter


def make_answer_cache_key(
    *,
    query: str,
    top_k: int,
    filters: MetadataFilter | None,
    sync_version: int,
    model_id: str = "",
) -> str:
    """Build a deterministic cache key sensitive to query, filters, top_k, and sync_version."""
    normalized_query = " ".join(query.lower().strip().split())
    normalized_filters = {
        k: sorted(v) for k, v in sorted((filters.to_dict() if filters else {}).items())
    }
    payload = {
        "q": normalized_query,
        "top_k": top_k,
        "filters": normalized_filters,
        "sync_version": sync_version,
        "model_id": model_id,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VersionedTTLLRUCache:
    """Thread-safe TTL/LRU cache that automatically invalidates on sync_version change."""

    def __init__(
        self,
        *,
        max_size: int = 256,
        ttl_seconds: float = 3600.0,
        initial_version: int = 0,
    ) -> None:
        self.max_size = max(0, max_size)
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._version = initial_version

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        self._evictions = 0

    def _sync_version_locked(self, sync_version: int) -> None:
        if sync_version != self._version:
            if self._entries:
                self._invalidations += 1
            self._entries.clear()
            self._version = sync_version

    def set_version(self, sync_version: int) -> None:
        """Advance cache version and flush stale entries immediately if changed."""
        with self._lock:
            self._sync_version_locked(sync_version)

    def get(self, key: str, sync_version: int) -> Any | None:
        """Return a deep copy of a live cached entry, or None on miss/expiry/version change."""
        if self.max_size == 0 or self.ttl_seconds == 0:
            with self._lock:
                self._sync_version_locked(sync_version)
                self._misses += 1
            return None

        now = time.monotonic()
        with self._lock:
            self._sync_version_locked(sync_version)
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None

            expires_at, value = entry
            if now >= expires_at:
                del self._entries[key]
                self._misses += 1
                return None

            self._entries.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: Any, sync_version: int) -> None:
        """Insert or update a cached entry under the current sync_version."""
        if self.max_size == 0 or self.ttl_seconds == 0:
            with self._lock:
                self._sync_version_locked(sync_version)
            return

        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._sync_version_locked(sync_version)
            self._entries[key] = (expires_at, copy.deepcopy(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        """Flush all entries while retaining statistics."""
        with self._lock:
            if self._entries:
                self._invalidations += 1
            self._entries.clear()

    def stats(self) -> dict[str, int | float]:
        """Return live cache occupancy and hit/miss/invalidation metrics."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "invalidations": self._invalidations,
                "evictions": self._evictions,
                "size": len(self._entries),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "sync_version": self._version,
            }
