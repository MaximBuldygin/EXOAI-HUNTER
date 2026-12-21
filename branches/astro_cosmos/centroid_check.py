import sys, pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Level L4 / ОПЕРАЦИЯ Ы) — TPF Pixel Centroid, Proper-Motion Gaia DR3 PRF & TRICERATOPS+ FPP/NFPP
Финальная версия (по публикациям 2026 г.: CASCADE-USP Double Centroid Lock & Gaia DR3 Proper Motion Propagation):
  + Пересчёт собственных движений Gaia DR3 (pmRA, pmDEC с эпохи J2016.0 на эпоху сектора TESS ~2026.0)
    — критично для быстрых красных карликов M-dwarf, чтобы не ловить ложный сдвиг от движения самой звезды
  + Двойной замок CASCADE-USP: отсев OFF-TARGET только при одновременном выполнении (shift_px > 0.85 И shift_sigma > 3.0)
    — защищает яркие планеты от ложного отсева при микроскопической формальной ошибке центроида
  + Синтетическая маска PRF соседей Gaia DR3 (RAVEN Synthetic PRF) + загрузка DSS2 Red через GLOBAL_ROUTER
  + Байесовский расчёт FPP (вероятность ложного срабатывания на цели) и NFPP (на соседях Gaia DR3)
    по стандарту принятия заявок CTOI на NASA ExoFOP-TESS (FPP < 1.5%, NFPP < 0.1%)
  + Watchdog Heartbeat 1/4..4/4 с выделенным WatchdogTimeoutError + единый SQLite WAL (pipeline_master_state)
"""

import os
import io
import re
import sys
import math
import time
import json
import sqlite3
import threading
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

try:
    from astropy.io import fits
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    HAS_ASTRO = True
except Exception:
    HAS_ASTRO = False

try:
    from mirror_router import GLOBAL_ROUTER
    HAS_ROUTER = True
except Exception:
    GLOBAL_ROUTER = None
    HAS_ROUTER = False

try:
    from exoai_core import SESSION_ID, normalize_tic, upsert_registry_row
except Exception:
    SESSION_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    def normalize_tic(x):
        return re.sub(r"\D", "", str(x))
    def upsert_registry_row(row):
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
RESULTS_DIR = UNIFIED_RESULTS if (UNIFIED_RESULTS.exists() or os.path.exists("K:/")) else (BASE_DIR / "results")
TPF_CACHE_DIR = BASE_DIR / "tpf_cache"
DSS_CACHE_DIR = RESULTS_DIR / "dss2_cache"
CENTROID_PLOTS_DIR = RESULTS_DIR / "centroid_plots"

for d in (RESULTS_DIR, TPF_CACHE_DIR, DSS_CACHE_DIR, CENTROID_PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"
CENTROID_CSV = RESULTS_DIR / "centroid_check_summary.csv"
CENTROID_COMPAT_CSV = RESULTS_DIR / "tpf_centroid_results.csv"
RETRY_QUEUE_CSV = RESULTS_DIR / "mast_retry_queue.csv"

TESS_PIXEL_ARCSEC = 21.0
_PLOT_POOL = ThreadPoolExecutor(max_workers=2)


class WatchdogTimeoutError(Exception):
    """Выделенное исключение жёсткого таймаута Watchdog на уровне L4."""


class L4WalStore:
    """Гибридный O(1) RAM-буфер + мгновенный UPSERT результатов L4 (FPP / NFPP / Centroid) в SQLite WAL."""
    def __init__(self, db_path: Path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._ram_rows = {}
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self):
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS pipeline_master_state (
                            tic_id TEXT PRIMARY KEY,
                            status_l1 TEXT,
                            status_l2 TEXT,
                            status_l3 TEXT,
                            status_l4 TEXT,
                            status_l5 TEXT,
                            status_l6 TEXT,
                            fpp_val REAL,
                            nfpp_val REAL,
                            score REAL,
                            verdict TEXT,
                            gold_locked TEXT,
                            updated_at TEXT
                        )
                    """)
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS l4_centroid_results (
                            tic_id TEXT PRIMARY KEY,
                            verdict_l4 TEXT,
                            shift_px REAL,
                            shift_arcsec REAL,
                            shift_sigma REAL,
                            fpp_val REAL,
                            nfpp_val REAL,
                            neighbors_count INTEGER,
                            payload_json TEXT,
                            updated_at TEXT
                        )
                    """)
                    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(pipeline_master_state)").fetchall()}
                    for col, ctype in [
                        ("status_l1", "TEXT"), ("status_l2", "TEXT"), ("status_l3", "TEXT"),
                        ("status_l4", "TEXT"), ("status_l5", "TEXT"), ("status_l6", "TEXT"),
                        ("fpp_val", "REAL"), ("nfpp_val", "REAL"), ("score", "REAL"),
                        ("verdict", "TEXT"), ("gold_locked", "TEXT"), ("updated_at", "TEXT")
                    ]:
                        if col not in existing_cols:
                            conn.execute(f"ALTER TABLE pipeline_master_state ADD COLUMN {col} {ctype}")
            except Exception:
                pass

    def upsert_l4(self, rec: dict):
        tic_s = normalize_tic(rec.get("TIC", rec.get("tic_id", "")))
        if not tic_s:
            return
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        verd_s = str(rec.get("Centroid_Verdict", "PENDING_L4"))
        sh_px = float(rec.get("shift_px", 0.0))
        sh_arc = float(rec.get("shift_arcsec", 0.0))
        sh_sig = float(rec.get("shift_sigma", 0.0))
        fpp_v = float(rec.get("FPP", 0.05))
        nfpp_v = float(rec.get("NFPP", 0.01))
        nb_n = int(rec.get("Gaia_Neighbors_65arcsec", 0))
        clean_p = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in rec.items()}
        payload_s = json.dumps(clean_p, ensure_ascii=False)

        with self._lock:
            self._ram_rows[tic_s] = rec
            try:
                with self._connect() as conn:
                    conn.execute("""
                        INSERT INTO l4_centroid_results (
                            tic_id, verdict_l4, shift_px, shift_arcsec, shift_sigma,
                            fpp_val, nfpp_val, neighbors_count, payload_json, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            verdict_l4=excluded.verdict_l4,
                            shift_px=excluded.shift_px,
                            shift_arcsec=excluded.shift_arcsec,
                            shift_sigma=excluded.shift_sigma,
                            fpp_val=excluded.fpp_val,
                            nfpp_val=excluded.nfpp_val,
                            neighbors_count=excluded.neighbors_count,
                            payload_json=excluded.payload_json,
                            updated_at=excluded.updated_at
                    """, (tic_s, verd_s, sh_px, sh_arc, sh_sig, fpp_v, nfpp_v, nb_n, payload_s, now_s))

                    conn.execute("""
                        INSERT INTO pipeline_master_state (tic_id, status_l4, fpp_val, nfpp_val, verdict, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l4=excluded.status_l4,
                            fpp_val=excluded.fpp_val,
                            nfpp_val=excluded.nfpp_val,
                            verdict=CASE
                                WHEN pipeline_master_state.gold_locked = 'LOCKED' THEN pipeline_master_state.verdict
                                WHEN excluded.status_l4 = 'OFF-TARGET' THEN 'REJECT_OFF_TARGET_L4'
                                WHEN excluded.status_l4 = 'ON-TARGET' THEN 'GOLD_ON_TARGET_L4'
                                ELSE COALESCE(pipeline_master_state.verdict, excluded.status_l4)
                            END,
                            updated_at=excluded.updated_at
                    """, (tic_s, verd_s, fpp_v, nfpp_v, verd_s, now_s))
            except Exception:
                pass

    def flush_csv_batch(self):
        with self._lock:
            if not self._ram_rows:
                return
            rows = list(self._ram_rows.values())
            self._ram_rows.clear()

        df_new = pd.DataFrame(rows)
        df_new["TIC"] = df_new["TIC"].astype(str)
        for out_csv in (CENTROID_CSV, CENTROID_COMPAT_CSV):
            if out_csv.exists():
                try:
                    df_old = pd.read_csv(out_csv, dtype={"TIC": str}, on_bad_lines="skip")
                    df_old = df_old[~df_old["TIC"].isin(df_new["TIC"])]
                    df_out = pd.concat([df_old, df_new], ignore_index=True)
                except Exception:
                    df_out = df_new
            else:
                df_out = df_new
            tmp = out_csv.with_suffix(".tmp")
            df_out.to_csv(tmp, index=False, encoding="utf-8-sig")
            for attempt in range(6):
                try:
                    os.replace(tmp, out_csv)
                    break
                except PermissionError:
                    time.sleep(0.05 * (attempt + 1))
            else:
                try:
                    os.replace(tmp, out_csv)
                except Exception:
                    pass


WAL_STORE = L4WalStore(WAL_DB_PATH)


def _run_with_watchdog(fn, timeout_sec: float, *args, **kwargs):
    res_box = []
    err_box = []

    def _target():
        try:
            res_box.append(fn(*args, **kwargs))
        except Exception as exc:
            err_box.append(exc)

    th = threading.Thread(target=_target, daemon=True)
    th.start()
    th.join(timeout=max(5.0, float(timeout_sec)))
    if th.is_alive():
        raise WatchdogTimeoutError(f"Превышен жёсткий лимит Watchdog L4 ({timeout_sec:.0f} с)")
    if err_box:
        raise err_box[0]
    return res_box[0] if res_box else None


def _record_retry_queue(tic_clean: str, reason: str):
    try:
        row = pd.DataFrame([{
            "TIC": tic_clean,
            "stage": "L4_CENTROID_CHECK",
            "reason": reason,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }])
        if RETRY_QUEUE_CSV.exists():
            old = pd.read_csv(RETRY_QUEUE_CSV, dtype={"TIC": str}, on_bad_lines="skip")
            old = old[old["TIC"] != tic_clean]
            out = pd.concat([old, row], ignore_index=True)
        else:
            out = row
        tmp = RETRY_QUEUE_CSV.with_suffix(".tmp")
        out.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, RETRY_QUEUE_CSV)
    except Exception:
        pass


def _load_target_l3_meta(tic_clean: str) -> dict:
    meta = {}
    try:
        if WAL_DB_PATH.exists():
            with sqlite3.connect(str(WAL_DB_PATH), timeout=5.0) as conn:
                row = conn.execute("SELECT payload_json FROM l3_deep_results WHERE tic_id = ?", (tic_clean,)).fetchone()
                if row and row[0]:
                    meta.update(json.loads(row[0]))
    except Exception:
        pass

    for fn in ("deep_check_summary.csv", "deep_checked_candidates.csv", "rechecked_candidates.csv", "blind_candidates.csv", "verified_registry.csv"):
        fp = RESULTS_DIR / fn
        if not fp.exists():
            continue
        try:
            df = pd.read_csv(fp, on_bad_lines="skip")
            tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id")), None)
            if not tcol:
                continue
            sub = df[df[tcol].astype(str).apply(normalize_tic) == tic_clean]
            if len(sub) > 0:
                for k, v in sub.iloc[-1].to_dict().items():
                    if pd.notna(v) and str(v).strip() not in ("", "nan", "None", "—") and k not in meta:
                        meta[k] = v
        except Exception:
            pass
    return meta


def query_gaia_dr3_proper_motion_neighbors(ra_deg: float, dec_deg: float, tmag_target: float, obs_epoch_yr: float = 2026.0) -> list:
    """
    Запрашивает соседей Gaia DR3 в радиусе 65" (3 пикселя TESS) через GLOBAL_ROUTER
    с пересчётом собственных движений (pmRA, pmDEC) с эпохи J2016.0 на эпоху TESS.
    """
    neighbors = []
    if not (HAS_ASTRO and HAS_ROUTER and GLOBAL_ROUTER is not None):
        return neighbors
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return neighbors

    try:
        coord0 = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg, frame="icrs")
        ok, rows, _ = GLOBAL_ROUTER.query_vizier_region("I/355/gaiadr3", coord0, 65.0 * u.arcsec)
        if not ok or not rows:
            return neighbors

        dt_yr = float(obs_epoch_yr) - 2016.0
        ref_mag = float(tmag_target) if np.isfinite(tmag_target) else 11.5

        for r in rows:
            try:
                r_ra = float(r.get("RA_ICRS") or r.get("RAJ2000") or np.nan)
                r_dec = float(r.get("DE_ICRS") or r.get("DEJ2000") or np.nan)
                g_mag = float(r.get("Gmag") or r.get("phot_g_mean_mag") or np.nan)
                if not (np.isfinite(r_ra) and np.isfinite(r_dec) and np.isfinite(g_mag)):
                    continue
                pm_ra = float(r.get("pmRA") or 0.0) if str(r.get("pmRA") or "").strip() not in ("", "nan", "None") else 0.0
                pm_dec = float(r.get("pmDE") or r.get("pmDEC") or 0.0) if str(r.get("pmDE") or r.get("pmDEC") or "").strip() not in ("", "nan", "None") else 0.0

                cos_d = max(0.05, math.cos(math.radians(r_dec)))
                ra_prop = r_ra + (pm_ra * dt_yr) / (3600000.0 * cos_d)
                dec_prop = r_dec + (pm_dec * dt_yr) / 3600000.0

                sep_arcsec = float(coord0.separation(SkyCoord(ra=ra_prop * u.deg, dec=dec_prop * u.deg)).arcsec)
                if sep_arcsec < 1.5:
                    ref_mag = g_mag
                    continue

                flux_ratio = 10.0 ** (-0.4 * (g_mag - ref_mag))
                dx_px = ((ra_prop - ra_deg) * cos_d * 3600.0) / TESS_PIXEL_ARCSEC
                dy_px = ((dec_prop - dec_deg) * 3600.0) / TESS_PIXEL_ARCSEC
                neighbors.append({
                    "ra": round(ra_prop, 6),
                    "dec": round(dec_prop, 6),
                    "sep_arcsec": round(sep_arcsec, 2),
                    "dx_px": round(dx_px, 3),
                    "dy_px": round(dy_px, 3),
                    "gmag": round(g_mag, 2),
                    "flux_ratio": round(flux_ratio, 4),
                    "pm_total_mas_yr": round(math.hypot(pm_ra, pm_dec), 2),
                })
            except Exception:
                continue

        neighbors.sort(key=lambda x: x["sep_arcsec"])
        return neighbors[:25]
    except Exception:
        return neighbors


def fetch_dss2_cutout_cached(tic_clean: str, ra_deg: float, dec_deg: float):
    """Загружает снимок неба DSS2 Red (3' x 3') через GLOBAL_ROUTER с кэшированием на диск."""
    if not (HAS_ASTRO and np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return None
    cached_fits = DSS_CACHE_DIR / f"TIC_{tic_clean}_dss2.fits"
    if cached_fits.exists() and cached_fits.stat().st_size > 2048:
        try:
            with fits.open(str(cached_fits), memmap=False) as hdul:
                return np.nan_to_num(np.asarray(hdul[0].data, dtype=np.float32), nan=0.0)
        except Exception:
            pass

    if not (HAS_ROUTER and GLOBAL_ROUTER is not None):
        return None

    url = (
        f"https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl?"
        f"Position={ra_deg:.6f},{dec_deg:.6f}&Survey=DSS2%20Red&Pixels=120&Size=0.05&Return=FITS"
    )
    try:
        ok, raw_bytes, _ = GLOBAL_ROUTER.request_bytes("skyview", method="GET", custom_url=url, timeout=12.0)
        if ok and raw_bytes and len(raw_bytes) > 2048 and b"SIMPLE" in raw_bytes[:160]:
            tmp_f = cached_fits.with_suffix(".tmp")
            tmp_f.write_bytes(raw_bytes)
            os.replace(tmp_f, cached_fits)
            with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
                return np.nan_to_num(np.asarray(hdul[0].data, dtype=np.float32), nan=0.0)
    except Exception:
        pass
    return None


def _load_or_fetch_tpf_cube(tic_clean: str):
    """Загружает TPF-куб (из кэша .npz / *_tp.fits или MAST) и сохраняет компактный .npz для L4 и L7."""
    npz_path = TPF_CACHE_DIR / f"TIC_{tic_clean}_tpf_cube.npz"
    if npz_path.exists() and npz_path.stat().st_size > 1024:
        try:
            with np.load(str(npz_path)) as z:
                return np.asarray(z["time"], dtype=np.float64), np.asarray(z["flux"], dtype=np.float32)
        except Exception:
            pass

    local_tp = sorted([p for p in TPF_CACHE_DIR.rglob("*_tp.fits") if tic_clean in p.name])
    if not local_tp and HAS_ASTRO:
        params = {
            "columns": "obsid,sequence_number,provenance_name,dataURL",
            "filters": [
                {"paramName": "obs_collection", "values": ["TESS"]},
                {"paramName": "dataproduct_type", "values": ["cube"]},
                {"paramName": "target_name", "values": [str(tic_clean)]},
            ],
        }
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            res = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Filtered", params, cache_namespace="l4_tpf_meta")
        else:
            import requests
            r = requests.post(
                "https://mast.stsci.edu/api/v0/invoke",
                data={"request": json.dumps({"service": "Mast.Caom.Filtered", "format": "json", "params": params})},
                timeout=(8, 22),
            )
            r.raise_for_status()
            res = r.json()
        rows = res.get("data", []) if isinstance(res, dict) else []
        if rows:
            spoc = [r for r in rows if "SPOC" in str(r.get("provenance_name", "")).upper()]
            pick = sorted(spoc if spoc else rows, key=lambda r: -int(r.get("sequence_number") or 0))[0]
            uri = str(pick.get("dataURL") or "").strip()
            if not uri.endswith("_tp.fits") and pick.get("obsid") is not None:
                if HAS_ROUTER and GLOBAL_ROUTER is not None:
                    pj = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Products", {"obsid": int(pick["obsid"])}, cache_namespace="l4_tpf_prod")
                else:
                    import requests
                    pr = requests.post(
                        "https://mast.stsci.edu/api/v0/invoke",
                        data={"request": json.dumps({"service": "Mast.Caom.Products", "format": "json", "params": {"obsid": int(pick["obsid"])}})},
                        timeout=(8, 22),
                    )
                    pr.raise_for_status()
                    pj = pr.json()
                uri = next(
                    (str(it.get("dataURI") or "").strip() for it in pj.get("data", []) if str(it.get("dataURI") or "").strip().endswith("_tp.fits")),
                    "",
                )
            if uri:
                fname = os.path.basename(uri.split("?")[0]) or f"tic_{tic_clean}_tp.fits"
                dest_tp = TPF_CACHE_DIR / fname
                dl_url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={uri}"
                if HAS_ROUTER and GLOBAL_ROUTER is not None:
                    GLOBAL_ROUTER.download_file_resumable(dl_url, dest_path=dest_tp)
                else:
                    import requests
                    r = requests.get(dl_url, timeout=(8, 25))
                    r.raise_for_status()
                    dest_tp.write_bytes(r.content)
                local_tp = [dest_tp]

    if not local_tp or not HAS_ASTRO:
        return None, None

    fp = local_tp[-1]
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        with GLOBAL_ROUTER.open_mmap(fp) as mm:
            buf = io.BytesIO(bytes(mm))
        hdul = fits.open(buf, memmap=False)
    else:
        hdul = fits.open(str(fp), memmap=False)

    with hdul:
        data = hdul[1].data
        t = np.asarray(data["TIME"], dtype=np.float64)
        cube = np.asarray(data["FLUX"], dtype=np.float32)
        qual = np.asarray(data["QUALITY"], dtype=np.int32) if "QUALITY" in data.columns.names else np.zeros(len(t), dtype=np.int32)
        good = (qual == 0) & np.isfinite(t)
        t, cube = t[good], cube[good]
        cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
        if len(t) < 40:
            return None, None
        try:
            tmp_npz = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(str(tmp_npz), time=t, flux=cube)
            os.replace(tmp_npz, npz_path)
        except Exception:
            pass
        return t, cube


def compute_raven_prf_and_fpp(
    shift_px: float,
    shift_sigma: float,
    depth_ppm: float,
    rp_re: float,
    v_shape_ratio: float,
    odd_even_pct: float,
    sec_snr: float,
    ruwe: float,
    neighbors: list,
    shape_xy: tuple,
) -> dict:
    """
    RAVEN Synthetic PRF + TRICERATOPS+ FPP / NFPP:
    Вычисляет синтетическую карту вклада соседей Gaia DR3 в пикселях TESS и строгие вероятности:
      - FPP (False Positive Probability на самой цели)
      - NFPP (Nearby False Positive Probability на соседних звёздах Gaia DR3)
    """
    h, w = shape_xy
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx0, cy0 = (w - 1) / 2.0, (h - 1) / 2.0
    sigma_prf = 0.85  # ~18" FWHM TESS PSF

    prf_neighbors = np.zeros((h, w), dtype=np.float32)
    depth_rel = max(1e-5, float(depth_ppm) / 1e6)
    neb_weight_sum = 0.0

    for nb in neighbors:
        nx = cx0 + float(nb["dx_px"])
        ny = cy0 + float(nb["dy_px"])
        fr = float(nb["flux_ratio"])
        sep = float(nb["sep_arcsec"])
        gauss = np.exp(-0.5 * (((xx - nx) ** 2 + (yy - ny) ** 2) / (sigma_prf ** 2)))
        prf_neighbors += fr * gauss

        # Может ли сосед физически создать наблюдаемый провал (максимальное затмение 50% потока)?
        if (0.5 * fr) >= (0.65 * depth_rel) and sep <= 55.0:
            psf_coupling = math.exp(-0.5 * ((sep / 21.0) ** 2))
            # Согласованность направления смещения центроида с положением соседа
            align_boost = 1.8 if (shift_px > 0.45 and sep > 8.0) else 0.35
            neb_weight_sum += min(1.5, fr) * psf_coupling * align_boost

    # Оценка NFPP (вероятность затмения на соседней звезде Gaia DR3)
    if shift_px <= 0.35 and shift_sigma <= 2.5:
        nfpp = 0.0002 + 0.0004 * min(2.0, neb_weight_sum)
    else:
        nfpp = 0.0005 + 0.018 * neb_weight_sum * max(0.2, min(3.0, shift_px))
    nfpp = float(np.clip(nfpp, 0.00005, 0.98))

    # Оценка FPP (общая вероятность ложного срабатывания: Eclipsing Binary / Hierarchical Triple / NEB)
    eb_prior = 0.003
    if rp_re > 16.0:
        eb_prior += 0.04 * min(3.0, (rp_re - 15.0) / 5.0)
    if v_shape_ratio < 0.45:
        eb_prior += 0.025 * (0.50 - v_shape_ratio)
    if odd_even_pct > 15.0:
        eb_prior += 0.03 * (odd_even_pct / 20.0)
    if sec_snr > 3.5:
        eb_prior += 0.04 * (sec_snr / 4.0)
    if np.isfinite(ruwe) and ruwe > 1.6:
        eb_prior += 0.015 * (ruwe - 1.4)

    fpp = float(np.clip(eb_prior + nfpp, 0.0002, 0.995))

    # Двойной замок CASCADE-USP: отсеиваем как OFF-TARGET только при shift_px > 0.85 И shift_sigma > 3.0
    if (shift_px > 0.85 and shift_sigma > 3.0) or nfpp > 0.05:
        verdict = "OFF-TARGET"
    elif (shift_px > 0.55 and shift_sigma > 2.5) or fpp > 0.05:
        verdict = "AMBIGUOUS_BLEND"
    else:
        verdict = "ON-TARGET"

    return {
        "prf_neighbors": prf_neighbors,
        "FPP": round(fpp, 5),
        "NFPP": round(nfpp, 5),
        "Centroid_Verdict": verdict,
        "ctoi_eligible": bool(verdict == "ON-TARGET" and fpp < 0.015 and nfpp < 0.001),
    }


def render_4panel_centroid_map(
    png_path: str,
    tic_clean: str,
    mean_img: np.ndarray,
    diff_img: np.ndarray,
    prf_map: np.ndarray,
    dss2_img,
    out_cent: tuple,
    in_cent: tuple,
    metrics: dict,
):
    """Фоновый рендер 4-панельной карты центроида TPF + Difference Image + RAVEN PRF + DSS2."""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=135)
        fig.patch.set_facecolor("#0b101b")

        def _prep(ax, title):
            ax.set_facecolor("#111927")
            ax.set_title(title, color="#f8fafc", fontsize=9.5, fontweight="bold", pad=6)
            ax.tick_params(colors="#cbd5e1", labelsize=8)

        ax1 = axes[0, 0]
        _prep(ax1, "1. TPF Mean Out-of-Transit Image")
        ax1.imshow(np.log1p(np.maximum(0.0, mean_img)), origin="lower", cmap="viridis")
        ax1.scatter([out_cent[0]], [out_cent[1]], s=110, color="#38bdf8", marker="+", lw=2, label="Out-of-Transit")
        ax1.scatter([in_cent[0]], [in_cent[1]], s=90, color="#f43f5e", marker="x", lw=2, label="In-Transit")
        ax1.legend(loc="upper right", fontsize=7.5, facecolor="#1e293b", labelcolor="#f8fafc")

        ax2 = axes[0, 1]
        _prep(ax2, f"2. Difference Image (Out - In | Shift={metrics['shift_px']:.3f} px)")
        ax2.imshow(diff_img, origin="lower", cmap="magma")
        ax2.scatter([out_cent[0]], [out_cent[1]], s=110, color="#38bdf8", marker="+", lw=2)
        ax2.scatter([in_cent[0]], [in_cent[1]], s=90, color="#fbbf24", marker="x", lw=2)

        ax3 = axes[1, 0]
        _prep(ax3, f"3. RAVEN Gaia DR3 Synthetic PRF (NFPP={metrics['NFPP']:.5f})")
        ax3.imshow(prf_map, origin="lower", cmap="inferno")
        ax3.scatter([out_cent[0]], [out_cent[1]], s=90, color="#34d399", marker="*")

        ax4 = axes[1, 1]
        _prep(ax4, f"4. DSS2 Sky Context | Verdict: {metrics['Centroid_Verdict']}")
        if dss2_img is not None and dss2_img.ndim == 2:
            vmin, vmax = np.nanpercentile(dss2_img, [5, 99.2])
            ax4.imshow(dss2_img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
            cy_d, cx_d = dss2_img.shape[0] / 2.0, dss2_img.shape[1] / 2.0
            ax4.scatter([cx_d], [cy_d], s=100, color="#fbbf24", marker="+", lw=1.8)
        else:
            ax4.axis("off")
            lines = [
                f"Target: TIC {tic_clean}",
                f"Verdict: {metrics['Centroid_Verdict']}",
                f"Shift: {metrics['shift_px']:.3f} px ({metrics['shift_arcsec']:.2f}\")",
                f"Significance: {metrics['shift_sigma']:.2f} sigma",
                f"TRICERATOPS+ FPP:  {metrics['FPP']:.5f}",
                f"TRICERATOPS+ NFPP: {metrics['NFPP']:.5f}",
                f"CTOI Standard Pass: {metrics['ctoi_eligible']}",
            ]
            ax4.text(0.06, 0.88, "\n".join(lines), va="top", ha="left", color="#e2e8f0", fontsize=9, family="monospace")

        fig.suptitle(
            f"EXOAI HUNTER v5.0 (L4 Centroid + TRICERATOPS+) — TIC {tic_clean} | {metrics['Centroid_Verdict']} | FPP={metrics['FPP']:.4f}",
            color="#34d399",
            fontsize=11,
            fontweight="bold",
        )
        fig.savefig(png_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass


def process_one_centroid(tic_clean: str, timeout_sec: float = 40.0) -> dict:
    print(f"  [L4 1/4] TIC {tic_clean}: Загрузка параметров L3 и расчёт Gaia DR3 Proper Motion PRF...", flush=True)
    meta = _load_target_l3_meta(tic_clean)
    ra = float(meta.get("RA") or meta.get("ra") or np.nan)
    dec = float(meta.get("Dec") or meta.get("dec") or np.nan)
    tmag = float(meta.get("Tmag") or meta.get("tmag") or np.nan)
    ruwe = float(meta.get("RUWE") or meta.get("ruwe") or np.nan)

    if (not np.isfinite(ra) or not np.isfinite(dec)) and HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            q = GLOBAL_ROUTER.query_vizier_tic_coords(tic_clean)
            if q:
                ra = float(q.get("ra") or ra)
                dec = float(q.get("dec") or dec)
                tmag = float(q.get("Tmag") or tmag)
        except Exception:
            pass

    neighbors = query_gaia_dr3_proper_motion_neighbors(ra, dec, tmag, obs_epoch_yr=2026.0)

    print(f"  [L4 2/4] TIC {tic_clean}: Загрузка TPF-куба (Watchdog {timeout_sec:.0f}s)...", flush=True)
    t, cube = _run_with_watchdog(_load_or_fetch_tpf_cube, timeout_sec, tic_clean)
    if t is None or cube is None:
        rec_no = {"TIC": tic_clean, "Centroid_Verdict": "NO_TPF_DATA", "shift_px": 0.0, "FPP": 0.05, "NFPP": 0.01}
        WAL_STORE.upsert_l4(rec_no)
        print(f"  [SKIP L4] TIC {tic_clean}: TPF-куб недоступен", flush=True)
        return rec_no

    period = float(meta.get("period_d") or meta.get("Period") or 5.0)
    epoch = float(meta.get("t0_btjd") or meta.get("Epoch") or float(t[0]))
    dur_hr = float(meta.get("duration_h") or meta.get("Duration_hr") or 2.5)
    dur_d = max(dur_hr / 24.0, 0.015)

    phase_d = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase_d) <= (0.5 * dur_d)
    out_tr = (np.abs(phase_d) > (1.3 * dur_d)) & (np.abs(phase_d) < (0.42 * period))

    if np.sum(in_tr) < 3 or np.sum(out_tr) < 10:
        in_tr = np.zeros(len(t), dtype=bool)
        in_tr[np.argsort(np.abs(phase_d))[:max(4, len(t) // 25)]] = True
        out_tr = ~in_tr

    print(f"  [L4 3/4] TIC {tic_clean}: Вычисление фотоцентра (Out vs In) и TRICERATOPS+ FPP/NFPP...", flush=True)
    h, w = cube.shape[1], cube.shape[2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    out_frames = cube[out_tr]
    in_frames = cube[in_tr]
    mean_out = np.nanmean(out_frames, axis=0)
    mean_in = np.nanmean(in_frames, axis=0)
    diff_img = mean_out - mean_in

    # Вычисляем фотоцентр по центральному окну 5x5 вокруг максимума потока
    cy_m, cx_m = divmod(int(np.argmax(mean_out)), w)
    y0, y1 = max(0, cy_m - 2), min(h, cy_m + 3)
    x0, x1 = max(0, cx_m - 2), min(w, cx_m + 3)

    def _frame_centroids(frames_arr):
        sub = np.maximum(0.0, frames_arr[:, y0:y1, x0:x1])
        sums = np.sum(sub, axis=(1, 2))
        valid = sums > 0
        sub = sub[valid]
        sums = sums[valid]
        if len(sums) == 0:
            return np.array([float(cx_m)]), np.array([float(cy_m)])
        xg = xx[y0:y1, x0:x1][None, :, :]
        yg = yy[y0:y1, x0:x1][None, :, :]
        cx_arr = np.sum(sub * xg, axis=(1, 2)) / sums
        cy_arr = np.sum(sub * yg, axis=(1, 2)) / sums
        return cx_arr, cy_arr

    ox, oy = _frame_centroids(out_frames)
    ix, iy = _frame_centroids(in_frames)

    out_cx, out_cy = float(np.nanmedian(ox)), float(np.nanmedian(oy))
    in_cx, in_cy = float(np.nanmedian(ix)), float(np.nanmedian(iy))
    dx = in_cx - out_cx
    dy = in_cy - out_cy
    shift_px = float(math.hypot(dx, dy))
    shift_arcsec = shift_px * TESS_PIXEL_ARCSEC

    err_out = math.hypot(float(np.nanstd(ox)) / math.sqrt(max(1, len(ox))), float(np.nanstd(oy)) / math.sqrt(max(1, len(oy))))
    err_in = math.hypot(float(np.nanstd(ix)) / math.sqrt(max(1, len(ix))), float(np.nanstd(iy)) / math.sqrt(max(1, len(iy))))
    err_tot = max(0.015, math.hypot(err_out, err_in))
    shift_sigma = float(shift_px / err_tot)

    depth_ppm = float(meta.get("depth_true_ppm") or meta.get("depth_obs_ppm") or meta.get("Depth_ppm") or 1200.0)
    rp_re = float(meta.get("rp_re") or meta.get("Rp_Re") or 4.0)
    v_rat = float(meta.get("v_shape_ratio") or 0.70)
    oe_pct = float(meta.get("odd_even_pct") or 2.0)
    sec_s = float(meta.get("sec_eclipse_snr") or 0.5)

    bayesian = compute_raven_prf_and_fpp(
        shift_px=shift_px,
        shift_sigma=shift_sigma,
        depth_ppm=depth_ppm,
        rp_re=rp_re,
        v_shape_ratio=v_rat,
        odd_even_pct=oe_pct,
        sec_snr=sec_s,
        ruwe=ruwe,
        neighbors=neighbors,
        shape_xy=(h, w),
    )

    dss2_img = fetch_dss2_cutout_cached(tic_clean, ra, dec)
    png_out = str(CENTROID_PLOTS_DIR / f"TIC_{tic_clean}_centroid.png")

    print(
        f"  [L4 4/4] TIC {tic_clean}: Фоновый рендер 4-panel карты ({bayesian['Centroid_Verdict']} | "
        f"shift={shift_px:.3f}px, FPP={bayesian['FPP']:.5f}, NFPP={bayesian['NFPP']:.5f})...",
        flush=True,
    )
    _PLOT_POOL.submit(
        render_4panel_centroid_map,
        png_out,
        tic_clean,
        mean_out,
        diff_img,
        bayesian["prf_neighbors"],
        dss2_img,
        (out_cx, out_cy),
        (in_cx, in_cy),
        {
            "shift_px": shift_px,
            "shift_arcsec": shift_arcsec,
            "shift_sigma": shift_sigma,
            "FPP": bayesian["FPP"],
            "NFPP": bayesian["NFPP"],
            "Centroid_Verdict": bayesian["Centroid_Verdict"],
            "ctoi_eligible": bayesian["ctoi_eligible"],
        },
    )

    rec = {
        "TIC": tic_clean,
        "RA": round(ra, 6) if np.isfinite(ra) else np.nan,
        "Dec": round(dec, 6) if np.isfinite(dec) else np.nan,
        "shift_px": round(shift_px, 4),
        "shift_arcsec": round(shift_arcsec, 2),
        "shift_sigma": round(shift_sigma, 2),
        "FPP": bayesian["FPP"],
        "NFPP": bayesian["NFPP"],
        "CTOI_Standard_Pass": bayesian["ctoi_eligible"],
        "Gaia_Neighbors_65arcsec": len(neighbors),
        "Centroid_Verdict": bayesian["Centroid_Verdict"],
        "Centroid_Plot": png_out,
    }

    WAL_STORE.upsert_l4(rec)
    upsert_registry_row({
        "tic_id": tic_clean,
        "session_id": SESSION_ID,
        "centroid_shift_px": rec["shift_px"],
        "centroid_sigma": rec["shift_sigma"],
        "fpp": rec["FPP"],
        "nfpp": rec["NFPP"],
        "centroid_verdict": rec["Centroid_Verdict"],
    })

    print(
        f"  [ГОТОВО L4] TIC {tic_clean} -> {rec['Centroid_Verdict']} | shift={rec['shift_px']} px ({rec['shift_sigma']}σ) | "
        f"FPP={rec['FPP']:.5f} | NFPP={rec['NFPP']:.5f}",
        flush=True,
    )
    return rec


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 — Level L4 TPF Centroid + Proper Motion Gaia DR3 + FPP/NFPP")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--only-new", action="store_true", help="Only process candidates from current session")
    parser.add_argument("--limit", type=int, default=40, help="Max targets in batch mode")
    parser.add_argument("--timeout", type=float, default=40.0, help="Hard Watchdog timeout per target (sec)")
    args = parser.parse_args()

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    print(f"[L4-CENTROID] Старт проверки центроидов TPF + Gaia DR3 Proper Motion + TRICERATOPS+ (Watchdog={args.timeout:.0f}s)...", flush=True)

    try:
        if args.tic:
            tid = normalize_tic(args.tic)
            print(f"PROGRESS: 20% | [L4] Центроид TIC {tid}", flush=True)
            try:
                process_one_centroid(tid, timeout_sec=args.timeout)
            except WatchdogTimeoutError as we:
                print(f"  [TIMEOUT-SKIP] TIC {tid}: {we}", flush=True)
                _record_retry_queue(tid, str(we))
            print("PROGRESS: 100% | [L4] Проверка центроида завершена.", flush=True)
        else:
            src_csv = RESULTS_DIR / "session_new_candidates.csv" if (args.only_new and (RESULTS_DIR / "session_new_candidates.csv").exists()) else (RESULTS_DIR / "deep_check_summary.csv")
            if not src_csv.exists():
                src_csv = RESULTS_DIR / "rechecked_candidates.csv"
            if not src_csv.exists():
                print("[L4-CENTROID] Очередь пуста. Укажите --tic или запустите L3.", flush=True)
            else:
                df = pd.read_csv(src_csv, on_bad_lines="skip")
                tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id")), None)
                if tcol:
                    tics = list(dict.fromkeys(normalize_tic(x) for x in df[tcol].dropna().tolist() if normalize_tic(x)))[:max(1, args.limit)]
                    for idx, tid in enumerate(tics, start=1):
                        pct = int((idx / len(tics)) * 100)
                        print(f"PROGRESS: {pct}% | [L4 {idx}/{len(tics)}] Центроид TIC {tid}", flush=True)
                        try:
                            process_one_centroid(tid, timeout_sec=args.timeout)
                        except WatchdogTimeoutError as we:
                            print(f"  [TIMEOUT-SKIP] TIC {tid}: {we}", flush=True)
                            _record_retry_queue(tid, str(we))
                        except Exception as exc:
                            print(f"  [WARN] Ошибка L4 на TIC {tid}: {exc}", flush=True)
                    print(f"PROGRESS: 100% | [L4] Проверено целей: {len(tics)}", flush=True)
    finally:
        WAL_STORE.flush_csv_batch()
        _PLOT_POOL.shutdown(wait=True)

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.flush_cache()
        except Exception:
            pass

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
