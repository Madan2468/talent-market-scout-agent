"""Long-term user preference memory backed by LangGraph InMemoryStore with JSON persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from langgraph.store.memory import InMemoryStore

logger = logging.getLogger(__name__)

PREF_KEY = "preferences"


def pref_namespace(user_id: str) -> tuple[str, ...]:
    """Consistent LangGraph Store namespace for a user's cross-run preferences."""
    clean_id = (user_id or "default").strip() or "default"
    return ("users", clean_id, "profile")


class PersistentMemoryStore(InMemoryStore):
    """InMemoryStore subclass that loads from and flushes to a local JSON file.

    Enables cross-run long-term memory (e.g., remembered currency, preferred work mode,
    last country code) across separate graph threads and process restarts.
    """

    def __init__(self, persist_path: Optional[str | Path] = ".scout_store.json") -> None:
        super().__init__()
        self._persist_path = Path(persist_path) if persist_path else None
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for entry in raw:
                    ns = tuple(entry.get("namespace", []))
                    key = entry.get("key")
                    val = entry.get("value")
                    if ns and key and isinstance(val, dict):
                        super().put(ns, key, val)
        except Exception as exc:  # pragma: no cover - defensive disk recovery
            logger.warning("Failed to load persistent store from %s: %s", self._persist_path, exc)

    def _save_to_disk(self) -> None:
        if not self._persist_path:
            return
        try:
            items = self.search((), limit=1000)
            payload = [
                {
                    "namespace": list(item.namespace),
                    "key": item.key,
                    "value": item.value,
                }
                for item in items
            ]
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to persist store to %s: %s", self._persist_path, exc)

    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Any = None,
        *,
        ttl: Optional[float] = None,
    ) -> None:
        super().put(namespace, key, value, index=index, ttl=ttl)
        self._save_to_disk()


def load_user_preferences(store: Optional[InMemoryStore], user_id: str) -> dict[str, Any]:
    """Read saved preferences (currency, work_mode, etc.) for user_id from Store."""
    if store is None:
        return {}
    item = store.get(pref_namespace(user_id), PREF_KEY)
    if item and isinstance(item.value, dict):
        return dict(item.value)
    return {}


def save_user_preferences(
    store: Optional[InMemoryStore],
    user_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Merge and persist non-empty user preferences in Store."""
    if store is None:
        return {}
    existing = load_user_preferences(store, user_id)
    cleaned = {k: v for k, v in updates.items() if v not in (None, "", "any")}
    if not cleaned:
        return existing
    merged = {**existing, **cleaned}
    store.put(pref_namespace(user_id), PREF_KEY, merged)
    return merged
