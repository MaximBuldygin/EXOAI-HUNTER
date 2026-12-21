#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 — GLOBAL_ROUTER (ОПЕРАЦИЯ Ы)
Реактивный Фоновый Разведчик (0 мс ожидания старта) + Умный Лифт приоритетов
+ Персональный анти-бан лимитер (1 запрос в 1 узел, последовательный резерв)
+ Вечный кэш SQLite WAL + Range + mmap + batch_tap_query + mast_invoke + flush_cache.
"""

import os
import io
import re
import csv
import time
import json
import mmap
import base64
import random
import sqlite3
import threading
import urllib.parse
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter

SAFETY_MARGIN = 1.25


def _t(connect_base: float, read_base: float):
    return (round(connect_base * SAFETY_MARGIN, 1), round(read_base * SAFETY_MARGIN, 1))


SCOUT_TIMEOUT = _t(7.0, 12.0)
TAP_TIMEOUT = _t(7.0, 18.0)
MAST_API_TIMEOUT = _t(8.0, 24.0)
FITS_DL_TIMEOUT = _t(9.0, 36.0)

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
RESULTS_DIR = UNIFIED_RESULTS if (UNIFIED_RESULTS.exists() or os.path.exists("K:/")) else (BASE_DIR / "results")
ROUTER_CACHE_DIR = RESULTS_DIR / "router_cache"
FITS_POOL_DIR = ROUTER_CACHE_DIR / "fits_pool"
ROUTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
FITS_POOL_DIR.mkdir(parents=True, exist_ok=True)

WAL_DB_PATH = ROUTER_CACHE_DIR / "eternal_wal_cache.sqlite"
HEALTH_JSON_PATH = ROUTER_CACHE_DIR / "mirror_health.json"

VIZIER_MIRRORS = [
    {"name": "INASAN-Moscow-RU", "region": "RU", "tap": "", "asu": "https://vizier.inasan.ru/viz-bin/asu-tsv"},
    {"name": "IDIA-CapeTown-AFRICA", "region": "AFRICA", "tap": "", "asu": "https://vizier.idia.ac.za/viz-bin/asu-tsv"},
    {"name": "CfA-Harvard-USA", "region": "USA", "tap": "", "asu": "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"},
    {"name": "CDS-Strasbourg-EU", "region": "EU", "tap": "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync", "asu": "https://vizier.cds.unistra.fr/viz-bin/asu-tsv"},
    {"name": "IUCAA-Pune-INDIA", "region": "INDIA", "tap": "", "asu": "http://vizier.iucaa.in/viz-bin/asu-tsv"},
    {"name": "NAOJ-Tokyo-JAPAN", "region": "JAPAN", "tap": "", "asu": "http://vizier.nao.ac.jp/viz-bin/asu-tsv"},
    {"name": "NAOC-Beijing-CHINA", "region": "CHINA", "tap": "", "asu": "http://vizier.china-vo.org/viz-bin/asu-tsv"},
]

GAIA_MIRRORS = [
    {"name": "ESA-ESAC-Spain", "url": "https://gea.esac.esa.int/tap-server/tap/sync"},
    {"name": "ARI-Heidelberg-DE", "url": "https://gaia.ari.uni-heidelberg.de/tap/sync"},
    {"name": "AIP-Potsdam-DE", "url": "https://gaia.aip.de/tap/sync"},
]

NASA_TAP_MIRRORS = [
    {"name": "NASA-Exoplanet-Archive", "url": "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"},
]

MAST_API_URL = "https://mast.stsci.edu/api/v0/invoke"
MAST_DL_BASE = "https://mast.stsci.edu/api/v0.1/Download/file"


def _parse_asu_tsv_rows(raw_text: str) -> list:
    """Умный парсер ответа VizieR asu-tsv (устойчив к шапке ИНАСАН, строкам единиц измерения и пробелам)."""
    if not raw_text:
        return []
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 2:
        return []

    hdr_idx = -1
    for i, ln in enumerate(lines[:10]):
        if any(tok in ln for tok in ("RAJ2000", "DEJ2000", "_RAJ2000", "TIC", "Tmag", "RUWE", "HIP", "pl_name")):
            hdr_idx = i
            break
    if hdr_idx < 0:
        hdr_idx = 0

    sep = "\t" if "\t" in lines[hdr_idx] else None
    headers = [h.strip() for h in (lines[hdr_idx].split("\t") if sep else lines[hdr_idx].split()) if h.strip()]
    if not headers:
        return []

    rows = []
    for ln in lines[hdr_idx + 1:]:
        s = ln.strip()
        if not s or set(s) <= set("-+ \t"):
            continue
        vals = [v.strip() for v in (ln.split("\t") if sep else ln.split())]
        if not vals:
            continue
        first_low = vals[0].lower()
        if first_low in ("deg", "mag", "arcsec", "mas/yr", "solrad", "solmass", "k", "---", "--"):
            continue
        if len(vals) >= 2 and vals[1].lower() in ("deg", "rad", "arcsec", "mag"):
            continue
        row_dict = {}
        for k, v in zip(headers, vals):
            row_dict[k] = v
        if row_dict:
            rows.append(row_dict)
    return rows


class EternalWalCache:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self):
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS kv_cache ("
                    "ns TEXT NOT NULL, k TEXT NOT NULL, v TEXT NOT NULL, ts REAL NOT NULL, "
                    "PRIMARY KEY (ns, k))"
                )

    def get(self, ns: str, k: str, ttl_sec: float = 86400 * 30, allow_stale: bool = False):
        with self._lock:
            try:
                with self._connect() as conn:
                    row = conn.execute("SELECT v, ts FROM kv_cache WHERE ns=? AND k=?", (ns, k)).fetchone()
                    if row and (allow_stale or ttl_sec <= 0 or (time.time() - row[1]) <= ttl_sec):
                        return row[0]
            except Exception:
                pass
        return None

    def put(self, ns: str, k: str, v: str):
        if not v:
            return
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO kv_cache (ns, k, v, ts) VALUES (?, ?, ?, ?)",
                        (ns, k, v, time.time()),
                    )
            except Exception:
                pass

    def stats(self):
        with self._lock:
            try:
                with self._connect() as conn:
                    cnt = conn.execute("SELECT COUNT(*) FROM kv_cache").fetchone()[0]
                sz_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
                return {"entries": int(cnt), "size_mb": sz_mb}
            except Exception:
                return {"entries": 0, "size_mb": 0.0}


class GlobalMirrorRouter:
    def __init__(self):
        self.cache = EternalWalCache(WAL_DB_PATH)
        self._lock = threading.Lock()
        self._host_locks = {}
        self._host_last_ts = {}
        self._local = threading.local()
        self._scouted = False
        self._scout_running = False
        self.active_profile = "SMART-LIFT+25%"
        self.mirror_state = {}
        self._load_warm_health()

    def _load_warm_health(self):
        """Подхватывает рейтинг скорости серверов с прошлого сеанса для мгновенного старта (0 мс)."""
        try:
            if HEALTH_JSON_PATH.exists():
                raw = json.loads(HEALTH_JSON_PATH.read_text(encoding="utf-8"))
                saved = raw.get("mirrors", {})
                if isinstance(saved, dict):
                    now = time.time()
                    for name, st in saved.items():
                        if isinstance(st, dict):
                            st_copy = dict(st)
                            if st_copy.get("open_until", 0.0) <= now:
                                st_copy["state"] = "CLOSED"
                                st_copy["open_until"] = 0.0
                            st_copy["strikes"] = 0
                            self.mirror_state[name] = st_copy
        except Exception:
            pass

    def _build_session(self):
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({
            "User-Agent": "EXOAI-HUNTER-v5.0/Operation-Y-",
            "Connection": "keep-alive",
            "Keep-Alive": "timeout=60, max=100",
        })
        return sess

    @property
    def session(self):
        sess = getattr(self._local, "sess", None)
        if sess is None:
            sess = self._build_session()
            self._local.sess = sess
        return sess

    def _reset_local_session(self):
        old = getattr(self._local, "sess", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        self._local.sess = self._build_session()

    def _pace_host(self, url: str):
        """Персональный анти-DDoS лимитер: вежливая пауза на каждый конкретный сервер."""
        try:
            host = urllib.parse.urlparse(url).netloc.lower() or "default"
        except Exception:
            host = "default"
        min_gap = 0.35 if "mast.stsci.edu" in host else 0.22
        with self._lock:
            hlock = self._host_locks.get(host)
            if hlock is None:
                hlock = threading.Lock()
                self._host_locks[host] = hlock
        with hlock:
            now = time.perf_counter()
            last = self._host_last_ts.get(host, 0.0)
            wait = (last + min_gap) - now
            if wait > 0:
                time.sleep(wait + random.uniform(0.01, 0.05))
            self._host_last_ts[host] = time.perf_counter()

    def _request_with_reset_retry(self, method: str, url: str, timeout, **kwargs):
        self._pace_host(url)
        for attempt in range(2):
            try:
                if method == "GET":
                    return self.session.get(url, timeout=timeout, **kwargs)
                return self.session.post(url, timeout=timeout, **kwargs)
            except Exception:
                if attempt == 0:
                    self._reset_local_session()
                    time.sleep(random.uniform(0.25, 0.55))
                else:
                    raise

    def _probe_one_mirror(self, group: str, name: str, url: str):
        time.sleep(random.uniform(0.05, 0.35))
        t0 = time.perf_counter()
        try:
            r = self._request_with_reset_retry("GET", url, timeout=SCOUT_TIMEOUT)
            lat_ms = int((time.perf_counter() - t0) * 1000)
            # 400/404/405/500 на пустой GET у API-шлюзов означает живой отклик сервера (не 403/429 и не таймаут)
            ok = r.status_code in (200, 400, 404, 405, 500)
            return group, name, ok, lat_ms, r.status_code
        except Exception as e:
            lat_ms = int((time.perf_counter() - t0) * 1000)
            return group, name, False, lat_ms, type(e).__name__

    def _scout_worker(self, verbose: bool = False):
        targets = []
        for m in VIZIER_MIRRORS:
            probe_u = (m["tap"] + "?REQUEST=getCapabilities") if m["tap"] else (m["asu"] + "?-meta&-out.max=1")
            targets.append(("VIZIER", m["name"], probe_u))
        for m in GAIA_MIRRORS:
            targets.append(("GAIA", m["name"], m["url"] + "?REQUEST=getCapabilities"))
        targets.append(("NASA", "NASA-Exoplanet-Archive", NASA_TAP_MIRRORS[0]["url"] + "?QUERY=SELECT+TOP+1+pl_name+FROM+pscomppars&FORMAT=csv"))
        targets.append(("MAST", "MAST-STScI-TESS", MAST_API_URL))
        targets.append(("SIMBAD", "SIMBAD-Strasbourg-EU", "https://simbad.u-strasbg.fr/simbad/sim-tap/sync?request=getCapabilities"))

        ordered_rows = []
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(self._probe_one_mirror, g, n, u) for g, n, u in targets]
                for fut in as_completed(futs):
                    grp, name, ok, lat, code = fut.result()
                    with self._lock:
                        prev = self.mirror_state.get(name, {})
                        self.mirror_state[name] = {
                            "group": grp,
                            "state": "CLOSED" if ok else "OPEN",
                            "last_latency_ms": lat,
                            "open_until": 0.0 if ok else (time.time() + 180.0),
                            "strikes": 0 if ok else 2,
                            "success_count": prev.get("success_count", 0) + (1 if ok else 0),
                            "fail_count": prev.get("fail_count", 0) + (0 if ok else 1),
                        }
                    ordered_rows.append((grp, name, ok, lat, code))

            ordered_rows.sort(key=lambda x: (0 if x[2] else 1, x[0], x[3]))
            online_cnt = sum(1 for r in ordered_rows if r[2])
            if verbose:
                for grp, name, ok, lat, code in ordered_rows:
                    if ok:
                        print(f"  [ONLINE]  [{grp:<6}] {name:<24} | Пинг: {lat:5d} мс", flush=True)
                    else:
                        print(f"  [OFFLINE] [{grp:<6}] {name:<24} | Таймаут: {lat:5d} мс ({code})", flush=True)
                st_wal = self.cache.stats()
                print("------------------------------------------------------------------", flush=True)
                print(
                    f"  [SCOUT] Активных узлов: {online_cnt}/{len(ordered_rows)} | "
                    f"Вечный кэш WAL: {st_wal['entries']} записей ({st_wal['size_mb']} МБ)",
                    flush=True,
                )
                print("==================================================================", flush=True)
            self.flush_cache()
        finally:
            with self._lock:
                self._scouted = True
                self._scout_running = False

    def run_scout(self, verbose: bool = True, background: bool = True):
        """Реактивный разведчик: по умолчанию стартует в фоне за 0 мс, не тормозя сканирование."""
        with self._lock:
            if self._scout_running:
                return
            self._scout_running = True

        if background:
            if verbose:
                st_wal = self.cache.stats()
                print(
                    f"  [SCOUT-BG] Фоновый Лифт узлов запущен (0 мс ожидания) | "
                    f"WAL: {st_wal['entries']} записей ({st_wal['size_mb']} МБ)",
                    flush=True,
                )
            t = threading.Thread(target=self._scout_worker, args=(False,), daemon=True)
            t.start()
        else:
            if verbose:
                print("==================================================================", flush=True)
                print(f"  [SCOUT] ПРЕДСТАРТОВАЯ ПРОВЕРКА СВЯЗИ ЦУП (допуск +25%, окно {SCOUT_TIMEOUT[1]}с)", flush=True)
                print("==================================================================", flush=True)
            self._scout_worker(verbose=verbose)

    def ensure_scouted(self, verbose: bool = False):
        if not self._scouted and not self._scout_running:
            self.run_scout(verbose=verbose, background=True)

    def get_active_mirrors(self):
        self.ensure_scouted(verbose=False)
        now = time.time()
        alive = []
        for idx, m in enumerate(VIZIER_MIRRORS):
            st = self.mirror_state.get(m["name"], {"state": "CLOSED", "last_latency_ms": 900 + idx * 100, "open_until": 0.0})
            if st.get("state") == "OPEN" and now < st.get("open_until", 0.0):
                continue
            alive.append((st.get("last_latency_ms", 900 + idx * 100), m))
        alive.sort(key=lambda x: x[0])
        return [m for _, m in alive] if alive else list(VIZIER_MIRRORS[:3])

    def mark_success(self, name: str, lat_ms: int = 100):
        """Умный Лифт вверх: поднимает быстрый живой узел на верхние этажи очереди."""
        with self._lock:
            st = self.mirror_state.setdefault(name, {"success_count": 0, "fail_count": 0})
            prev_lat = st.get("last_latency_ms", lat_ms)
            smooth_lat = int(prev_lat * 0.4 + int(lat_ms) * 0.6)
            st["state"] = "CLOSED"
            st["open_until"] = 0.0
            st["strikes"] = 0
            st["last_latency_ms"] = max(50, smooth_lat)
            st["success_count"] = st.get("success_count", 0) + 1

    def mark_failure(self, name: str, ban_sec: float = 180.0, hard_ban: bool = False):
        """Умный Лифт вниз: при 1-м сбое опускает на нижний этаж (+5000 мс), при 2-м — ставит на паузу."""
        with self._lock:
            st = self.mirror_state.setdefault(name, {"success_count": 0, "fail_count": 0})
            strikes = st.get("strikes", 0) + (2 if hard_ban else 1)
            st["strikes"] = strikes
            st["fail_count"] = st.get("fail_count", 0) + 1
            if strikes >= 2:
                st["state"] = "OPEN"
                st["open_until"] = time.time() + ban_sec
            else:
                st["last_latency_ms"] = st.get("last_latency_ms", 1000) + 5000

    def _is_banned_html(self, text: str) -> bool:
        low = text[:600].lower()
        return ("too many requests" in low) or ("<html" in low and "votable" not in low)

    def _try_asu_tic_fallback(self, adql: str) -> str:
        """Если TAP-узлы недоступны или запрос по IV/39/tic82, пробует быстрый asu-tsv через ИНАСАН/зеркала."""
        m_tic = re.search(r'IV/39/tic82["\s]+WHERE\s+(?:ID|TIC)\s*=\s*(\d+)', adql, flags=re.IGNORECASE)
        if not m_tic:
            return ""
        tic_s = m_tic.group(1)
        for node in self.get_active_mirrors():
            asu_u = node.get("asu", "")
            if not asu_u:
                continue
            t0 = time.perf_counter()
            try:
                params = {
                    "-source": "IV/39/tic82",
                    "TIC": tic_s,
                    "-out": "TIC,RAJ2000,DEJ2000,Tmag,Teff,rad,mass,logg,rho,contratio",
                    "-out.max": "1",
                }
                r = self._request_with_reset_retry("GET", asu_u, params=params, timeout=TAP_TIMEOUT)
                if r.status_code == 200 and not self._is_banned_html(r.text):
                    rows = _parse_asu_tsv_rows(r.text)
                    if rows:
                        r0 = rows[0]
                        r0.setdefault("ID", r0.get("TIC", tic_s))
                        r0.setdefault("ra", r0.get("RAJ2000", ""))
                        r0.setdefault("dec", r0.get("DEJ2000", ""))
                        buf = io.StringIO()
                        writer = csv.DictWriter(buf, fieldnames=list(r0.keys()))
                        writer.writeheader()
                        writer.writerow(r0)
                        self.mark_success(node["name"], int((time.perf_counter() - t0) * 1000))
                        return buf.getvalue()
            except Exception:
                pass
        return ""

    def query_tap_text(self, service: str, adql: str, fmt: str = "csv", cache_namespace: str = "tap_general") -> str:
        cache_key = f"{service}:{fmt}:{adql}"
        cached = self.cache.get(cache_namespace, cache_key)
        if cached:
            return cached

        self.ensure_scouted(verbose=False)
        if service == "tap_vizier" and "IV/39/tic82" in adql:
            asu_csv = self._try_asu_tic_fallback(adql)
            if asu_csv:
                self.cache.put(cache_namespace, cache_key, asu_csv)
                return asu_csv

        if service == "tap_gaia":
            nodes = [{"name": m["name"], "tap": m["url"], "asu": ""} for m in GAIA_MIRRORS]
        elif service == "tap_nasa":
            nodes = [{"name": m["name"], "tap": m["url"], "asu": ""} for m in NASA_TAP_MIRRORS]
        else:
            nodes = self.get_active_mirrors()

        for node in nodes[:4]:
            tap_u = node.get("tap", "")
            if not tap_u:
                continue
            t0 = time.perf_counter()
            try:
                r = self._request_with_reset_retry(
                    "POST",
                    tap_u,
                    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": fmt, "QUERY": adql},
                    timeout=TAP_TIMEOUT,
                )
                lat = int((time.perf_counter() - t0) * 1000)
                if r.status_code == 200 and not self._is_banned_html(r.text):
                    self.mark_success(node["name"], lat)
                    self.cache.put(cache_namespace, cache_key, r.text)
                    return r.text
                is_ban = r.status_code in (403, 429)
                self.mark_failure(node["name"], ban_sec=300.0 if is_ban else 120.0, hard_ban=is_ban)
            except Exception:
                self.mark_failure(node["name"], ban_sec=150.0)

        stale = self.cache.get(cache_namespace, cache_key, allow_stale=True)
        return stale if stale else ""

    def batch_tap_query(self, service: str, adql: str, fmt: str = "csv", cache_namespace: str = "batch_tap", cache_key: str = None):
        """Универсальный метод: при передаче cache_key (как в L3 deep_check) возвращает (ok, rows, tag), иначе строку."""
        ns = cache_key if cache_key else cache_namespace
        txt = self.query_tap_text(service, adql, fmt=fmt, cache_namespace=ns)
        if cache_key is not None:
            if not txt:
                return False, [], "OFFLINE"
            rows = list(csv.DictReader(io.StringIO(txt)))
            return True, rows, "ROUTER-TAP"
        return txt

    def request_bytes(self, service: str, method: str = "GET", params: dict = None, custom_url: str = "", cache_namespace: str = "bytes_cache", cache_key_raw: str = "", timeout=None) -> bytes:
        """Скачивание и кэширование бинарных ресурсов (например, PNG-снимков DSS2 SkyView для L4)."""
        ck = cache_key_raw or f"{service}:{custom_url}:{json.dumps(params or {}, sort_keys=True)}"
        cached_b64 = self.cache.get(cache_namespace, ck)
        if cached_b64:
            try:
                return base64.b64decode(cached_b64.encode("ascii"))
            except Exception:
                pass

        to = timeout if timeout is not None else TAP_TIMEOUT
        r = self._request_with_reset_retry(method.upper(), custom_url, params=params, timeout=to)
        if r.status_code == 200 and r.content:
            try:
                self.cache.put(cache_namespace, ck, base64.b64encode(r.content).decode("ascii"))
            except Exception:
                pass
            return r.content
        return b""

    def query_vizier_tic_coords(self, tic_id):
        tic_s = re.sub(r"[^0-9]", "", str(tic_id))
        if not tic_s:
            return None
        cached = self.cache.get("tic82_coords", tic_s)
        if cached:
            try:
                return json.loads(cached)
            except Exception:
                pass

        self.ensure_scouted(verbose=False)
        for node in self.get_active_mirrors()[:4]:
            t0 = time.perf_counter()
            try:
                if node.get("asu"):
                    params = {
                        "-source": "IV/39/tic82",
                        "TIC": tic_s,
                        "-out": "TIC,RAJ2000,DEJ2000,Tmag,rad,mass,Teff,logg,contratio",
                        "-out.max": "1",
                    }
                    r = self._request_with_reset_retry("GET", node["asu"], params=params, timeout=TAP_TIMEOUT)
                    if r.status_code == 200 and not self._is_banned_html(r.text):
                        rows = _parse_asu_tsv_rows(r.text)
                        if rows:
                            row = rows[0]
                            ra_s = row.get("RAJ2000") or row.get("_RAJ2000")
                            dec_s = row.get("DEJ2000") or row.get("_DEJ2000")
                            if ra_s and dec_s:
                                out = {
                                    "ra": float(ra_s),
                                    "dec": float(dec_s),
                                    "Tmag": float(row["Tmag"]) if row.get("Tmag") else float("nan"),
                                    "rad": float(row["rad"]) if row.get("rad") else 1.0,
                                    "mass": float(row["mass"]) if row.get("mass") else 1.0,
                                    "Teff": float(row["Teff"]) if row.get("Teff") else 5778.0,
                                    "logg": float(row["logg"]) if row.get("logg") else 4.44,
                                    "contratio": float(row["contratio"]) if row.get("contratio") else 0.0,
                                }
                                self.mark_success(node["name"], int((time.perf_counter() - t0) * 1000))
                                self.cache.put("tic82_coords", tic_s, json.dumps(out))
                                return out
                if node.get("tap"):
                    adql = f'SELECT TOP 1 TIC, RAJ2000, DEJ2000, Tmag, rad, mass, Teff, logg, contratio FROM "IV/39/tic82" WHERE TIC = {int(tic_s)}'
                    r = self._request_with_reset_retry("POST", node["tap"], data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=TAP_TIMEOUT)
                    if r.status_code == 200 and not self._is_banned_html(r.text):
                        rows = list(csv.DictReader(io.StringIO(r.text)))
                        if rows:
                            row = rows[0]
                            out = {
                                "ra": float(row["RAJ2000"]),
                                "dec": float(row["DEJ2000"]),
                                "Tmag": float(row["Tmag"]) if row.get("Tmag") else float("nan"),
                                "rad": float(row["rad"]) if row.get("rad") else 1.0,
                                "mass": float(row["mass"]) if row.get("mass") else 1.0,
                                "Teff": float(row["Teff"]) if row.get("Teff") else 5778.0,
                                "logg": float(row["logg"]) if row.get("logg") else 4.44,
                                "contratio": float(row["contratio"]) if row.get("contratio") else 0.0,
                            }
                            self.mark_success(node["name"], int((time.perf_counter() - t0) * 1000))
                            self.cache.put("tic82_coords", tic_s, json.dumps(out))
                            return out
                self.mark_failure(node["name"])
            except Exception:
                self.mark_failure(node["name"])

        stale = self.cache.get("tic82_coords", tic_s, allow_stale=True)
        if stale:
            try:
                return json.loads(stale)
            except Exception:
                pass
        return None

    def query_vizier_region(self, catalog_id: str, coord, radius):
        ra = float(coord.ra.deg)
        dec = float(coord.dec.deg)
        rad_deg = float(radius.to("deg").value)
        cache_k = f"{catalog_id}:{ra:.5f}:{dec:.5f}:{rad_deg:.5f}"
        cached = self.cache.get("vizier_region", cache_k)
        if cached:
            try:
                obj = json.loads(cached)
                return True, obj["rows"], f"{obj['tag']}/WAL"
            except Exception:
                pass

        self.ensure_scouted(verbose=False)
        for node in self.get_active_mirrors()[:4]:
            t0 = time.perf_counter()
            try:
                if node.get("asu"):
                    params = {"-source": catalog_id, "-c": f"{ra:.6f} {dec:.6f}", "-c.rd": f"{rad_deg:.6f}", "-out.max": "10"}
                    r = self._request_with_reset_retry("GET", node["asu"], params=params, timeout=TAP_TIMEOUT)
                    if r.status_code == 200 and not self._is_banned_html(r.text):
                        rows = _parse_asu_tsv_rows(r.text)
                        self.mark_success(node["name"], int((time.perf_counter() - t0) * 1000))
                        self.cache.put("vizier_region", cache_k, json.dumps({"rows": rows, "tag": node["name"]}))
                        return True, rows, node["name"]
                if node.get("tap"):
                    adql = f'SELECT TOP 10 * FROM "{catalog_id}" WHERE 1=CONTAINS(POINT(\'ICRS\', RAJ2000, DEJ2000), CIRCLE(\'ICRS\', {ra:.6f}, {dec:.6f}, {rad_deg:.6f}))'
                    r = self._request_with_reset_retry("POST", node["tap"], data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=TAP_TIMEOUT)
                    if r.status_code == 200 and not self._is_banned_html(r.text):
                        rows = list(csv.DictReader(io.StringIO(r.text)))
                        self.mark_success(node["name"], int((time.perf_counter() - t0) * 1000))
                        self.cache.put("vizier_region", cache_k, json.dumps({"rows": rows, "tag": node["name"]}))
                        return True, rows, node["name"]
                self.mark_failure(node["name"])
            except Exception:
                self.mark_failure(node["name"])

        stale = self.cache.get("vizier_region", cache_k, allow_stale=True)
        if stale:
            try:
                obj = json.loads(stale)
                return True, obj["rows"], f"{obj['tag']}/WAL-STALE"
            except Exception:
                pass
        return False, [], "OFFLINE"

    def query_nasa_ipac_tap(self, table: str, ra: float, dec: float, radius_arcsec: float = 15.0):
        rad_deg = radius_arcsec / 3600.0
        cache_k = f"{table}:{ra:.5f}:{dec:.5f}:{rad_deg:.5f}"
        cached = self.cache.get("nasa_tap", cache_k)
        if cached:
            try:
                return True, json.loads(cached), "NASA-WAL"
            except Exception:
                pass
        cols = "pl_name,hostname" if table == "pscomppars" else "toi,tfopwg_disp"
        adql = f"SELECT TOP 5 {cols} FROM {table} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{rad_deg:.6f}))"
        txt = self.query_tap_text("tap_nasa", adql, fmt="csv", cache_namespace="nasa_tap_raw")
        if txt:
            rows = list(csv.DictReader(io.StringIO(txt)))
            self.cache.put("nasa_tap", cache_k, json.dumps(rows))
            return True, rows, "NASA-TAP"
        return False, [], "NASA-OFFLINE"

    def query_simbad_region(self, coord, radius):
        ra = float(coord.ra.deg)
        dec = float(coord.dec.deg)
        rad_deg = float(radius.to("deg").value)
        cache_k = f"{ra:.5f}:{dec:.5f}:{rad_deg:.5f}"
        cached = self.cache.get("simbad", cache_k)
        if cached:
            try:
                return True, json.loads(cached), "SIMBAD-WAL"
            except Exception:
                pass
        adql = f"SELECT TOP 10 main_id, otype FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1"
        try:
            r = self._request_with_reset_retry(
                "GET",
                "https://simbad.u-strasbg.fr/simbad/sim-tap/sync",
                params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=TAP_TIMEOUT,
            )
            if r.status_code == 200:
                data = r.json().get("data", [])
                otypes = [str(row[1]) for row in data if len(row) > 1 and row[1]]
                self.cache.put("simbad", cache_k, json.dumps(otypes))
                return True, otypes, "SIMBAD-EU"
        except Exception:
            pass
        return False, [], "SIMBAD-OFFLINE"

    def query_gaia_tap_fallback(self, ra: float, dec: float, radius_arcsec: float = 15.0):
        rad_deg = radius_arcsec / 3600.0
        adql = f"SELECT TOP 5 source_id, ruwe, non_single_star FROM gaiadr3.gaia_source_lite WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{rad_deg:.6f}))=1"
        txt = self.query_tap_text("tap_gaia", adql, fmt="csv", cache_namespace="gaia_tap")
        if txt:
            rows = list(csv.DictReader(io.StringIO(txt)))
            return True, rows, "GAIA-EU"
        return False, [], "GAIA-OFFLINE"

    def mast_invoke(self, service: str, params: dict, cache_namespace: str = "mast_api") -> dict:
        key = f"{service}:{json.dumps(params, sort_keys=True)}"
        cached = self.cache.get(cache_namespace, key)
        if cached:
            try:
                return json.loads(cached)
            except Exception:
                pass
        payload = {"service": service, "format": "json", "params": params}
        r = self._request_with_reset_retry("POST", MAST_API_URL, data={"request": json.dumps(payload)}, timeout=MAST_API_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        self.cache.put(cache_namespace, key, json.dumps(data))
        return data

    def download_file_resumable(self, url: str, dest_path: Path = None, chunk_kb: int = 512) -> Path:
        if dest_path is None:
            fname = os.path.basename(urllib.parse.urlparse(url).path) or f"dl_{int(time.time())}.bin"
            dest_path = FITS_POOL_DIR / fname
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists() and dest_path.stat().st_size > 1024:
            return dest_path

        part_path = dest_path.with_suffix(dest_path.suffix + ".part")
        for attempt in range(3):
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            try:
                self._pace_host(url)
                with self.session.get(url, headers=headers, stream=True, timeout=FITS_DL_TIMEOUT) as r:
                    if r.status_code == 416 and existing > 0:
                        os.replace(part_path, dest_path)
                        return dest_path
                    r.raise_for_status()
                    mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                    with open(part_path, mode) as f:
                        for chunk in r.iter_content(chunk_size=chunk_kb * 1024):
                            if chunk:
                                f.write(chunk)
                        f.flush()
                        os.fsync(f.fileno())
                os.replace(part_path, dest_path)
                return dest_path
            except Exception:
                self._reset_local_session()
                if attempt == 2:
                    raise
                time.sleep(0.6 * (attempt + 1))
        return dest_path

    @contextmanager
    def open_mmap(self, file_path: Path):
        p = Path(file_path)
        with open(p, "rb") as f:
            if p.stat().st_size == 0:
                yield b""
            else:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    yield mm
                finally:
                    mm.close()

    def flush_cache(self):
        try:
            data = {
                "active_profile": self.active_profile,
                "wal_cache": self.cache.stats(),
                "mirrors": self.mirror_state,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            tmp = HEALTH_JSON_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, HEALTH_JSON_PATH)
        except Exception:
            pass


GLOBAL_ROUTER = GlobalMirrorRouter()
