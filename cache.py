import json
import time
import hashlib
import logging
import threading
from typing import Any, Dict, Optional

from config import Config

logger = logging.getLogger("cache")

try:
    import redis as redis_lib
except ImportError:
    redis_lib = None


class CacheService:
    """Optionale Redis-Cache- und Inflight-Lock-Schicht mit automatischem In-Memory-Fallback."""

    _instance: Optional["CacheService"] = None
    _init_lock = threading.Lock()

    def __init__(self, redis_url: Optional[str] = None):
        self._redis_url = (redis_url if redis_url is not None else Config.REDIS_URL).strip()
        self._client = None
        self._mem_lock = threading.Lock()
        self._mem_cache: Dict[str, tuple[float, str]] = {}
        self._mem_locks: Dict[str, float] = {}
        self._connect_redis()

    @classmethod
    def get_instance(cls) -> "CacheService":
        with cls._init_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset_instance(cls):
        """Setzt die Singleton-Instanz zurück (z. B. für Tests oder Konfigurationswechsel)."""
        with cls._init_lock:
            cls._instance = None

    def _connect_redis(self):
        if not self._redis_url:
            logger.info("REDIS_URL nicht gesetzt – verwende lokalen In-Memory-Cache.")
            return
        if redis_lib is None:
            logger.warning("Paket 'redis' nicht installiert – verwende lokalen In-Memory-Cache.")
            return
        try:
            client = redis_lib.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
            client.ping()
            self._client = client
            logger.info("Verbunden mit Redis-Cache.")
        except Exception as exc:
            logger.warning(f"Redis nicht erreichbar ({exc}) – falle auf lokalen In-Memory-Cache zurück.")
            self._client = None

    @property
    def is_redis_active(self) -> bool:
        return self._client is not None

    @staticmethod
    def _hash_key(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def get_json(self, key: str) -> Optional[Any]:
        """Liest einen JSON-Wert aus Redis oder In-Memory-Cache."""
        if self._client is not None:
            try:
                raw = self._client.get(key)
                return json.loads(raw) if raw is not None else None
            except Exception as exc:
                logger.warning(f"Redis get_json fehlgeschlagen ({exc}), nutze Fallback.")

        now = time.time()
        with self._mem_lock:
            entry = self._mem_cache.get(key)
            if not entry:
                return None
            expires_at, raw = entry
            if now >= expires_at:
                del self._mem_cache[key]
                return None
            return json.loads(raw)

    def set_json(self, key: str, value: Any, ttl: int = 60):
        """Speichert einen JSON-Wert mit TTL (Sekunden) im Cache."""
        raw = json.dumps(value)
        if self._client is not None:
            try:
                self._client.setex(key, max(1, int(ttl)), raw)
                return
            except Exception as exc:
                logger.warning(f"Redis set_json fehlgeschlagen ({exc}), nutze Fallback.")

        expires_at = time.time() + max(1, int(ttl))
        with self._mem_lock:
            self._mem_cache[key] = (expires_at, raw)

    def delete_prefix(self, prefix: str):
        """Löscht alle Cache-Einträge mit dem angegebenen Präfix."""
        if self._client is not None:
            try:
                keys = list(self._client.scan_iter(match=f"{prefix}*"))
                if keys:
                    self._client.delete(*keys)
                return
            except Exception as exc:
                logger.warning(f"Redis delete_prefix fehlgeschlagen ({exc}), nutze Fallback.")

        with self._mem_lock:
            to_delete = [k for k in self._mem_cache if k.startswith(prefix)]
            for k in to_delete:
                del self._mem_cache[k]

    def acquire_inflight_lock(self, resource_path: str, ttl: int = 300) -> bool:
        """
        Verhindert doppelte/parallele Verarbeitung derselben Datei (Webhook-Debounce).
        Gibt True zurück, wenn der Lock neu gesetzt wurde; False, wenn er bereits aktiv ist.
        """
        lock_key = f"ki_sorter:inflight:{self._hash_key(resource_path)}"
        ttl_sec = max(10, int(ttl))

        if self._client is not None:
            try:
                return bool(self._client.set(lock_key, "1", nx=True, ex=ttl_sec))
            except Exception as exc:
                logger.warning(f"Redis Lock fehlgeschlagen ({exc}), nutze In-Memory-Lock.")

        now = time.time()
        with self._mem_lock:
            # Abgelaufene Locks bereinigen
            expired = [k for k, exp in self._mem_locks.items() if now >= exp]
            for k in expired:
                del self._mem_locks[k]

            if lock_key in self._mem_locks:
                return False
            self._mem_locks[lock_key] = now + ttl_sec
            return True

    def release_inflight_lock(self, resource_path: str):
        """Gibt einen Inflight-Lock nach Abschluss der Verarbeitung frei."""
        lock_key = f"ki_sorter:inflight:{self._hash_key(resource_path)}"
        if self._client is not None:
            try:
                self._client.delete(lock_key)
                return
            except Exception as exc:
                logger.warning(f"Redis Lock-Release fehlgeschlagen ({exc}), nutze Fallback.")

        with self._mem_lock:
            self._mem_locks.pop(lock_key, None)
