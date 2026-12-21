import os
import json
import time
import zlib
import hashlib
import sqlite3
import threading
from collections import OrderedDict
from typing import Any, Optional, Tuple


class CacheManager:
    """
    Двухуровневый потокобезопасный кэш-менеджер ядра EXOAI HUNTER v5.0:
      - Уровень 1: Горячий LRU-буфер в RAM (OrderedDict, до 1024 ключей, ~0.001 мс)
      - Уровень 2: Вечный SQLite WAL с прозрачным zlib-сжатием (>2 КБ, ~0.2 мс)
      - Защита от параллельных дублей (Single-Flight key locks)
      - Автоматический контроль дисковой квоты тяжелых FITS/TPF-кэшей (2.0 ГБ)
    """

    def __init__(
        self,
        base_dir: str,
        branch_name: str = "astro_cosmos",
        ram_capacity: int = 1024,
        max_disk_gb: float = 2.0,
    ):
        self.base_dir = os.path.abspath(base_dir)
        self.branch_name = str(branch_name or "default")
        self.ram_capacity = max(64, int(ram_capacity))
        self.max_disk_bytes = int(float(max_disk_gb) * (1024 ** 3))

        self.cache_dir = os.path.join(self.base_dir, f"cache_{self.branch_name}")
        os.makedirs(self.cache_dir, exist_ok=True)

        self.results_dir = self._resolve_results_dir()
        os.makedirs(self.results_dir, exist_ok=True)
        self.wal_db_path = os.path.join(self.results_dir, "exoai_eternal_wal_cache.sqlite")

        self._ram_lru: OrderedDict[str, Tuple[Any, Optional[float]]] = OrderedDict()
        self._global_lock = threading.RLock()
        self._key_locks: dict[str, threading.RLock] = {}

        self.stats = {
            "ram_hits": 0,
            "wal_hits": 0,
            "disk_hits": 0,
            "misses": 0,
            "writes": 0,
        }

        self._init_wal_schema()

    def _resolve_results_dir(self) -> str:
        env_dir = os.environ.get("EXOAI_RESULTS_DIR", "").strip()
        if env_dir:
            return os.path.abspath(env_dir)
        cand = os.path.join(self.base_dir, "results")
        if os.path.isdir(cand):
            return cand
        parent_cand = os.path.join(os.path.dirname(self.base_dir), "results")
        if os.path.isdir(parent_cand):
            return parent_cand
        return cand

    def _connect_wal(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.wal_db_path, timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def _init_wal_schema(self) -> None:
        with self._global_lock:
            try:
                with self._connect_wal() as conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS branch_shared_cache (
                            cache_key TEXT PRIMARY KEY,
                            branch TEXT NOT NULL,
                            payload BLOB NOT NULL,
                            is_compressed INTEGER NOT NULL DEFAULT 0,
                            created_ts REAL NOT NULL,
                            expires_ts REAL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_bsc_expires ON branch_shared_cache(expires_ts);"
                    )
                    conn.commit()
            except Exception:
                pass

    def _make_key(self, namespace: str, identifier: Any) -> str:
        raw = f"{self.branch_name}::{namespace}::{json.dumps(identifier, sort_keys=True, default=str)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_key_lock(self, namespace: str, identifier: Any) -> threading.RLock:
        k = self._make_key(namespace, identifier)
        with self._global_lock:
            lock = self._key_locks.get(k)
            if lock is None:
                lock = threading.RLock()
                self._key_locks[k] = lock
            return lock

    def _ram_get(self, key: str) -> Tuple[bool, Any]:
        with self._global_lock:
            item = self._ram_lru.get(key)
            if item is None:
                return False, None
            val, exp = item
            if exp is not None and time.time() > exp:
                self._ram_lru.pop(key, None)
                return False, None
            self._ram_lru.move_to_end(key)
            return True, val

    def _ram_put(self, key: str, value: Any, expires_ts: Optional[float]) -> None:
        with self._global_lock:
            self._ram_lru[key] = (value, expires_ts)
            self._ram_lru.move_to_end(key)
            while len(self._ram_lru) > self.ram_capacity:
                self._ram_lru.popitem(last=False)

    def get_json(self, namespace: str, identifier: Any, default: Any = None) -> Any:
        key = self._make_key(namespace, identifier)

        hit, val = self._ram_get(key)
        if hit:
            self.stats["ram_hits"] += 1
            return val

        now = time.time()
        try:
            with self._connect_wal() as conn:
                row = conn.execute(
                    "SELECT payload, is_compressed, expires_ts FROM branch_shared_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    blob, is_comp, exp = row
                    if exp is None or exp >= now:
                        raw_bytes = zlib.decompress(blob) if is_comp else blob
                        if isinstance(raw_bytes, str):
                            raw_bytes = raw_bytes.encode("utf-8")
                        parsed = json.loads(raw_bytes.decode("utf-8"))
                        self._ram_put(key, parsed, exp)
                        self.stats["wal_hits"] += 1
                        return parsed
                    else:
                        conn.execute("DELETE FROM branch_shared_cache WHERE cache_key = ?", (key,))
                        conn.commit()
        except Exception:
            pass

        disk_file = os.path.join(self.cache_dir, f"{key}.json")
        if os.path.isfile(disk_file):
            try:
                with open(disk_file, "r", encoding="utf-8") as f:
                    wrapper = json.load(f)
                exp = wrapper.get("expires_ts")
                if exp is None or exp >= now:
                    parsed = wrapper.get("data")
                    self._ram_put(key, parsed, exp)
                    self.stats["disk_hits"] += 1
                    return parsed
                else:
                    try:
                        os.remove(disk_file)
                    except OSError:
                        pass
            except Exception:
                pass

        self.stats["misses"] += 1
        return default

    def set_json(
        self,
        namespace: str,
        identifier: Any,
        data: Any,
        ttl_sec: Optional[float] = None,
        mirror_disk: bool = False,
    ) -> bool:
        key = self._make_key(namespace, identifier)
        now = time.time()
        exp = (now + float(ttl_sec)) if ttl_sec is not None else None

        try:
            raw_bytes = json.dumps(data, ensure_ascii=False).encode("utf-8")
        except Exception:
            return False

        self._ram_put(key, data, exp)

        if len(raw_bytes) > 2048:
            payload = zlib.compress(raw_bytes, level=6)
            is_comp = 1
        else:
            payload = raw_bytes
            is_comp = 0

        try:
            with self._connect_wal() as conn:
                conn.execute(
                    """
                    INSERT INTO branch_shared_cache (cache_key, branch, payload, is_compressed, created_ts, expires_ts)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload = excluded.payload,
                        is_compressed = excluded.is_compressed,
                        created_ts = excluded.created_ts,
                        expires_ts = excluded.expires_ts
                    """,
                    (key, self.branch_name, sqlite3.Binary(payload), is_comp, now, exp),
                )
                conn.commit()
        except Exception:
            pass

        if mirror_disk:
            disk_file = os.path.join(self.cache_dir, f"{key}.json")
            tmp_file = f"{disk_file}.{os.getpid()}.{threading.get_ident()}.tmp"
            wrapper = {"created_ts": now, "expires_ts": exp, "data": data}
            for attempt in range(4):
                try:
                    with open(tmp_file, "w", encoding="utf-8") as f:
                        json.dump(wrapper, f, ensure_ascii=False)
                    os.replace(tmp_file, disk_file)
                    break
                except PermissionError:
                    time.sleep(0.05 * (attempt + 1))
                except Exception:
                    break
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass

        self.stats["writes"] += 1
        return True

    def delete_json(self, namespace: str, identifier: Any) -> None:
        key = self._make_key(namespace, identifier)
        with self._global_lock:
            self._ram_lru.pop(key, None)
        try:
            with self._connect_wal() as conn:
                conn.execute("DELETE FROM branch_shared_cache WHERE cache_key = ?", (key,))
                conn.commit()
        except Exception:
            pass
        disk_file = os.path.join(self.cache_dir, f"{key}.json")
        if os.path.isfile(disk_file):
            try:
                os.remove(disk_file)
            except OSError:
                pass

    def enforce_disk_quota(self, max_gb: Optional[float] = None) -> dict:
        """
        Контролирует суммарный объём тяжёлых дисковых кэшей (FITS/TPF/DSS2/TESSELLATE),
        удаляя самые старые по времени доступа (LRU) файлы при превышении лимита 2.0 ГБ.
        Никогда не удаляет золотые графики, MCMC-фиты, паспорта CTOI и SQLite WAL.
        """
        limit_bytes = int(float(max_gb) * (1024 ** 3)) if max_gb is not None else self.max_disk_bytes
        target_subdirs = [
            "tess_cache",
            "dss2_cache",
            "router_cache",
            "tessellate_diff_cache",
        ]
        files_meta = []
        total_size = 0

        for sub in target_subdirs:
            folder = os.path.join(self.results_dir, sub)
            if not os.path.isdir(folder):
                continue
            for root, _, fnames in os.walk(folder):
                for fn in fnames:
                    fp = os.path.join(root, fn)
                    try:
                        st = os.stat(fp)
                        total_size += st.st_size
                        files_meta.append((st.st_atime, st.st_size, fp))
                    except OSError:
                        continue

        removed_files = 0
        freed_bytes = 0
        if total_size > limit_bytes:
            files_meta.sort(key=lambda x: x[0])
            for _, fsize, fp in files_meta:
                if total_size <= int(limit_bytes * 0.85):
                    break
                try:
                    os.remove(fp)
                    total_size -= fsize
                    freed_bytes += fsize
                    removed_files += 1
                except OSError:
                    continue

        return {
            "quota_gb": round(limit_bytes / (1024 ** 3), 2),
            "current_mb": round(total_size / (1024 ** 2), 2),
            "removed_files": removed_files,
            "freed_mb": round(freed_bytes / (1024 ** 2), 2),
        }

    def prune_expired(self, max_gb: Optional[float] = None) -> dict:
        now = time.time()
        deleted_wal = 0
        try:
            with self._connect_wal() as conn:
                cur = conn.execute(
                    "DELETE FROM branch_shared_cache WHERE expires_ts IS NOT NULL AND expires_ts < ?",
                    (now,),
                )
                deleted_wal = cur.rowcount or 0
                conn.commit()
        except Exception:
            pass

        with self._global_lock:
            expired_ram = [k for k, (_, exp) in self._ram_lru.items() if exp is not None and exp < now]
            for k in expired_ram:
                self._ram_lru.pop(k, None)

        quota_info = self.enforce_disk_quota(max_gb=max_gb)
        return {
            "wal_pruned": deleted_wal,
            "ram_pruned": len(expired_ram),
            **quota_info,
        }

    def get_stats(self) -> dict:
        wal_count = 0
        try:
            with self._connect_wal() as conn:
                row = conn.execute("SELECT COUNT(*) FROM branch_shared_cache").fetchone()
                if row:
                    wal_count = int(row[0])
        except Exception:
            pass
        return {
            **self.stats,
            "ram_entries": len(self._ram_lru),
            "wal_entries": wal_count,
            "quota_gb": round(self.max_disk_bytes / (1024 ** 3), 2),
        }
