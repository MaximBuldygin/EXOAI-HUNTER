import sys, pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Level L3 / ОПЕРАЦИЯ Ы) — Deep Check, Astrophysics & Watchdog Vetting
Исправленная и состыкованная версия:
  + Исправлен SyntaxError в render_5panel_diagnostic
  + Корректный вызов GLOBAL_ROUTER.query_vizier_region(SkyCoord, Quantity) для RAVEN Neighbor Dilution (42")
  + Единая папка графиков RESULTS_DIR / "deep_plots" (+ совместимость с deep_check_plots) для L6 и HTML
  + Watchdog Heartbeat телеметрия 1/5..5/5 с жёстким таймаут-скипом зависших целей
  + Early-Exit каскад по 1-му сектору (FAS-XAI) + ExoNet Temperature Scaling (T*)
  + Гибридное сохранение O(1) RAM -> SQLite WAL (pipeline_master_state + l3_deep_results) + пакетный CSV
"""

import os
import io
import re
import csv
import sys
import math
import time
import json
import socket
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
    from astropy.timeseries import BoxLeastSquares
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
FITS_CACHE_DIR = RESULTS_DIR / "tess_cache"
DEEP_PLOTS_DIR = RESULTS_DIR / "deep_plots"
COMPAT_PLOTS_DIR = RESULTS_DIR / "deep_check_plots"

for d in (RESULTS_DIR, FITS_CACHE_DIR, DEEP_PLOTS_DIR, COMPAT_PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"
DEEP_SUMMARY_CSV = RESULTS_DIR / "deep_check_summary.csv"
DEEP_COMPAT_CSV = RESULTS_DIR / "deep_checked_candidates.csv"
RETRY_QUEUE_CSV = RESULTS_DIR / "mast_retry_queue.csv"
CALIB_JSON_PATHS = [
    BASE_DIR / "transit_temperature_calib.json",
    RESULTS_DIR / "transit_temperature_calib.json",
]

MOMENTUM_ALIASES = (0.50, 1.00, 6.85, 13.70, 27.40)
_PLOT_POOL = ThreadPoolExecutor(max_workers=2)


class WatchdogTimeoutError(Exception):
    """Выделенное исключение жёсткого таймаута Watchdog на одну звезду."""


class L3WalStore:
    """Гибридный буфер O(1) RAM + мгновенный UPSERT в SQLite WAL без перезаписи CSV на каждую цель."""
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
                        CREATE TABLE IF NOT EXISTS l3_deep_results (
                            tic_id TEXT PRIMARY KEY,
                            score REAL,
                            verdict TEXT,
                            period_d REAL,
                            epoch REAL,
                            duration_hr REAL,
                            depth_true_ppm REAL,
                            rp_re REAL,
                            v_shape_ratio REAL,
                            odd_even_pct REAL,
                            sec_eclipse_snr REAL,
                            ttv_rms_min REAL,
                            rho_star_seager REAL,
                            t_eq_k REAL,
                            hz_status TEXT,
                            raven_dilution REAL,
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

    def upsert_l3(self, rec: dict):
        tic_s = normalize_tic(rec.get("TIC", rec.get("tic_id", "")))
        if not tic_s:
            return
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        score_v = float(rec.get("Score", 0.0))
        verdict_s = str(rec.get("Verdict", "PENDING_L3"))
        clean_p = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in rec.items()}
        payload_s = json.dumps(clean_p, ensure_ascii=False)

        with self._lock:
            self._ram_rows[tic_s] = rec
            try:
                with self._connect() as conn:
                    conn.execute("""
                        INSERT INTO l3_deep_results (
                            tic_id, score, verdict, period_d, epoch, duration_hr, depth_true_ppm,
                            rp_re, v_shape_ratio, odd_even_pct, sec_eclipse_snr, ttv_rms_min,
                            rho_star_seager, t_eq_k, hz_status, raven_dilution, payload_json, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            score=excluded.score,
                            verdict=excluded.verdict,
                            period_d=excluded.period_d,
                            epoch=excluded.epoch,
                            duration_hr=excluded.duration_hr,
                            depth_true_ppm=excluded.depth_true_ppm,
                            rp_re=excluded.rp_re,
                            v_shape_ratio=excluded.v_shape_ratio,
                            odd_even_pct=excluded.odd_even_pct,
                            sec_eclipse_snr=excluded.sec_eclipse_snr,
                            ttv_rms_min=excluded.ttv_rms_min,
                            rho_star_seager=excluded.rho_star_seager,
                            t_eq_k=excluded.t_eq_k,
                            hz_status=excluded.hz_status,
                            raven_dilution=excluded.raven_dilution,
                            payload_json=excluded.payload_json,
                            updated_at=excluded.updated_at
                    """, (
                        tic_s, score_v, verdict_s,
                        float(rec.get("period_d", 0.0)), float(rec.get("t0_btjd", 0.0)),
                        float(rec.get("duration_h", 0.0)), float(rec.get("depth_true_ppm", 0.0)),
                        float(rec.get("rp_re", 0.0)), float(rec.get("v_shape_ratio", 0.0)),
                        float(rec.get("odd_even_pct", 0.0)), float(rec.get("sec_eclipse_snr", 0.0)),
                        float(rec.get("ttv_rms_min", 0.0)), float(rec.get("rho_star_seager", 0.0)),
                        float(rec.get("t_eq_k", 0.0)), str(rec.get("hz_status", "N/A")),
                        float(rec.get("raven_dilution", 1.0)), payload_s, now_s
                    ))
                    conn.execute("""
                        INSERT INTO pipeline_master_state (tic_id, status_l3, score, verdict, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l3=excluded.status_l3,
                            score=excluded.score,
                            verdict=CASE
                                WHEN pipeline_master_state.gold_locked = 'LOCKED' THEN pipeline_master_state.verdict
                                ELSE excluded.verdict
                            END,
                            updated_at=excluded.updated_at
                    """, (tic_s, verdict_s, score_v, verdict_s, now_s))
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
        for out_csv in (DEEP_SUMMARY_CSV, DEEP_COMPAT_CSV):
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


WAL_STORE = L3WalStore(WAL_DB_PATH)


def _load_temperature_star() -> float:
    for cp in CALIB_JSON_PATHS:
        if cp.exists():
            try:
                d = json.loads(cp.read_text(encoding="utf-8"))
                t_s = float(d.get("temperature_T_star", 1.57))
                if 0.5 <= t_s <= 5.0:
                    return t_s
            except Exception:
                pass
    return 1.57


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
        raise WatchdogTimeoutError(f"Превышен жёсткий лимит Watchdog ({timeout_sec:.0f} с)")
    if err_box:
        raise err_box[0]
    return res_box[0] if res_box else None


def _record_retry_queue(tic_clean: str, reason: str):
    try:
        row = pd.DataFrame([{
            "TIC": tic_clean,
            "stage": "L3_DEEP_CHECK",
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


def compute_raven_gaia_dilution(tic_clean: str, ra_deg: float, dec_deg: float, tmag_target: float, base_contratio: float) -> tuple:
    """
    RAVEN Gaia DR3 Neighbor Dilution (радиус 42" = 2 пикселя TESS):
    Корректно вызывает GLOBAL_ROUTER.query_vizier_region(catalog_id, SkyCoord, Quantity)
    и вычисляет суммарный коэффициент разбавления потока соседними звёздами Gaia DR3.
    """
    dilution = 1.0 + max(0.0, float(base_contratio if np.isfinite(base_contratio) else 0.0))
    neighbors = []
    if not (HAS_ASTRO and HAS_ROUTER and GLOBAL_ROUTER is not None):
        return round(dilution, 4), neighbors
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return round(dilution, 4), neighbors

    try:
        coord = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg, frame="icrs")
        ok, rows, _ = GLOBAL_ROUTER.query_vizier_region("I/355/gaiadr3", coord, 42.0 * u.arcsec)
        if not ok or not rows:
            return round(dilution, 4), neighbors

        ref_mag = float(tmag_target) if np.isfinite(tmag_target) else 11.5
        extra_flux = 0.0
        for r in rows:
            try:
                r_ra = float(r.get("RA_ICRS") or r.get("RAJ2000") or np.nan)
                r_dec = float(r.get("DE_ICRS") or r.get("DEJ2000") or np.nan)
                g_mag = float(r.get("Gmag") or r.get("phot_g_mean_mag") or np.nan)
                if not (np.isfinite(r_ra) and np.isfinite(r_dec) and np.isfinite(g_mag)):
                    continue
                sep_arcsec = float(coord.separation(SkyCoord(ra=r_ra * u.deg, dec=r_dec * u.deg)).arcsec)
                if sep_arcsec < 1.5:
                    ref_mag = g_mag
                    continue
                if sep_arcsec <= 42.0:
                    prf_w = math.exp(-0.5 * ((sep_arcsec / 21.0) ** 2))
                    flux_ratio = (10.0 ** (-0.4 * (g_mag - ref_mag))) * prf_w
                    extra_flux += flux_ratio
                    neighbors.append({
                        "ra": round(r_ra, 6),
                        "dec": round(r_dec, 6),
                        "sep_arcsec": round(sep_arcsec, 2),
                        "gmag": round(g_mag, 2),
                        "flux_ratio": round(flux_ratio, 4),
                    })
            except Exception:
                continue

        dilution = max(dilution, 1.0 + extra_flux)
        neighbors.sort(key=lambda x: x["sep_arcsec"])
        return round(float(dilution), 4), neighbors[:15]
    except Exception:
        return round(dilution, 4), neighbors


def _extract_fits_lc(fits_path: Path):
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        with GLOBAL_ROUTER.open_mmap(fits_path) as mm:
            buf = io.BytesIO(bytes(mm))
        hdul = fits.open(buf, memmap=False)
    else:
        hdul = fits.open(str(fits_path), memmap=False)

    with hdul:
        data = hdul[1].data
        cols = [c.upper() for c in data.columns.names]
        t = np.asarray(data["TIME"], dtype=np.float64)
        col_f = next((c for c in ("PDCSAP_FLUX", "SAP_FLUX", "KSPSAP_FLUX") if c in cols), None)
        if not col_f:
            return None, None
        f = np.asarray(data[col_f], dtype=np.float64)
        qual = np.asarray(data["QUALITY"], dtype=np.int32) if "QUALITY" in cols else np.zeros(len(t), dtype=np.int32)
        m = (qual == 0) & np.isfinite(t) & np.isfinite(f) & (f > 0)
        t, f = t[m], f[m]
        if len(t) < 80:
            return None, None
        med = float(np.nanmedian(f))
        if not np.isfinite(med) or med <= 0:
            return None, None
        f_norm = f / med
        win = max(51, min(301, (len(f_norm) // 25) | 1))
        trend = pd.Series(f_norm).rolling(win, center=True, min_periods=1).median().to_numpy()
        trend = np.where(np.isfinite(trend) & (trend > 0), trend, 1.0)
        return t, f_norm / trend


def _fetch_tess_sectors_routed(tic_clean: str, max_sectors: int = 3) -> list:
    if not HAS_ASTRO:
        raise RuntimeError("Библиотека astropy не установлена")

    local_fits = sorted([p for p in FITS_CACHE_DIR.rglob("*_lc.fits") if tic_clean in p.name])
    sector_series = []
    for fp in local_fits[:max_sectors]:
        try:
            t, f = _extract_fits_lc(fp)
            if t is not None:
                sector_series.append((fp.name, t, f))
        except Exception:
            try:
                fp.unlink()
            except Exception:
                pass

    if sector_series:
        return sector_series

    params = {
        "columns": "obsid,sequence_number,provenance_name,dataURL",
        "filters": [
            {"paramName": "obs_collection", "values": ["TESS"]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
            {"paramName": "target_name", "values": [str(tic_clean)]},
        ],
    }
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        res = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Filtered", params, cache_namespace="l3_mast_lc_meta")
    else:
        import requests
        r = requests.post(
            "https://mast.stsci.edu/api/v0/invoke",
            data={"request": json.dumps({"service": "Mast.Caom.Filtered", "format": "json", "params": params})},
            timeout=(6, 18),
        )
        r.raise_for_status()
        res = r.json()

    rows = res.get("data", []) if isinstance(res, dict) else []
    if not rows:
        return []

    spoc = [r for r in rows if "SPOC" in str(r.get("provenance_name", "")).upper()]
    use_rows = sorted(spoc if spoc else rows, key=lambda r: -int(r.get("sequence_number") or 0))[:max_sectors]

    for r_item in use_rows:
        uri = str(r_item.get("dataURL") or "").strip()
        if not uri.endswith(("_lc.fits", "_llc.fits")):
            obsid = r_item.get("obsid")
            if obsid is None:
                continue
            if HAS_ROUTER and GLOBAL_ROUTER is not None:
                p_json = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Products", {"obsid": int(obsid)}, cache_namespace="l3_mast_products")
            else:
                import requests
                pr = requests.post(
                    "https://mast.stsci.edu/api/v0/invoke",
                    data={"request": json.dumps({"service": "Mast.Caom.Products", "format": "json", "params": {"obsid": int(obsid)}})},
                    timeout=(6, 18),
                )
                pr.raise_for_status()
                p_json = pr.json()
            uri = next(
                (str(it.get("dataURI") or "").strip() for it in p_json.get("data", []) if str(it.get("dataURI") or "").strip().endswith(("_lc.fits", "_llc.fits"))),
                "",
            )
        if not uri:
            continue

        fname = os.path.basename(uri.split("?")[0]) or f"tic_{tic_clean}_s{r_item.get('sequence_number', 0)}_lc.fits"
        dest_fits = FITS_CACHE_DIR / fname
        dl_url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={uri}"
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            GLOBAL_ROUTER.download_file_resumable(dl_url, dest_path=dest_fits)
        else:
            import requests
            r = requests.get(dl_url, timeout=(6, 20))
            r.raise_for_status()
            dest_fits.write_bytes(r.content)

        t, f = _extract_fits_lc(dest_fits)
        if t is not None:
            sector_series.append((fname, t, f))

    return sector_series


def _analyze_transit_physics(t: np.ndarray, f: np.ndarray, hint: dict, star: dict, dilution: float) -> dict:
    t_span = float(np.max(t) - np.min(t))
    period = float(hint.get("period") or 0.0)
    epoch = float(hint.get("epoch") or 0.0)
    dur_hr = float(hint.get("duration_hr") or 0.0)

    if period <= 0.2 or epoch <= 0.0 or dur_hr <= 0.1:
        min_p = 0.55
        max_p = min(65.0, max(2.0, t_span * 0.48))
        t_b = t[::max(1, len(t) // 18000)]
        f_b = f[::max(1, len(f) // 18000)]
        bls = BoxLeastSquares(t_b, f_b)
        res = bls.autopower(np.linspace(0.04, min(0.30, max_p * 0.12), 7), minimum_period=min_p, maximum_period=max_p, frequency_factor=1.3)
        pwr = np.array(res.power, copy=True)
        for al in MOMENTUM_ALIASES:
            pwr[np.abs(res.period - al) < 0.03] = 0.0
        idx = int(np.argmax(pwr))
        period = float(res.period[idx])
        epoch = float(res.transit_time[idx])
        dur_hr = float(res.duration[idx] * 24.0)

    dur_d = max(dur_hr / 24.0, 0.015)
    phase_d = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase_d) <= (0.5 * dur_d)
    core_tr = np.abs(phase_d) <= (0.20 * dur_d)
    wing_tr = (np.abs(phase_d) > (0.25 * dur_d)) & (np.abs(phase_d) <= (0.48 * dur_d))
    out_tr = (np.abs(phase_d) > (1.3 * dur_d)) & (np.abs(phase_d) < (0.42 * period))

    if np.sum(in_tr) < 4 or np.sum(out_tr) < 20:
        return {"valid": False, "reason": "Недостаточно точек в транзите"}

    f_out = float(np.nanmedian(f[out_tr]))
    sigma_out = max(float(1.4826 * np.nanmedian(np.abs(f[out_tr] - f_out))), 1e-5)
    depth_obs = max(0.0, f_out - float(np.nanmedian(f[in_tr])))
    depth_true = depth_obs * dilution
    snr = float((depth_obs / sigma_out) * math.sqrt(int(np.sum(in_tr))))

    d_core = max(1e-6, f_out - float(np.nanmedian(f[core_tr]))) if np.sum(core_tr) >= 2 else depth_obs
    d_wing = max(0.0, f_out - float(np.nanmedian(f[wing_tr]))) if np.sum(wing_tr) >= 2 else (0.75 * d_core)
    v_shape_ratio = float(np.clip(d_wing / d_core, 0.05, 1.05))
    shape_label = "U-SHAPE" if v_shape_ratio >= 0.62 else ("HYBRID" if v_shape_ratio >= 0.45 else "V-SHAPE")

    tr_idx = np.round((t[in_tr] - epoch) / period).astype(int)
    f_in_vals = f[in_tr]
    odd_m = (tr_idx % 2) != 0
    even_m = (tr_idx % 2) == 0
    if np.sum(odd_m) >= 2 and np.sum(even_m) >= 2:
        d_odd = max(0.0, f_out - float(np.nanmedian(f_in_vals[odd_m])))
        d_even = max(0.0, f_out - float(np.nanmedian(f_in_vals[even_m])))
        odd_even_pct = float(abs(d_odd - d_even) / max(depth_obs, 1e-5) * 100.0)
        odd_even_sigma = float(abs(d_odd - d_even) / (sigma_out * math.sqrt(1.0 / np.sum(odd_m) + 1.0 / np.sum(even_m))))
    else:
        odd_even_pct = 0.0
        odd_even_sigma = 0.0

    sec_d = ((t - (epoch + 0.5 * period) + 0.5 * period) % period) - 0.5 * period
    sec_in = np.abs(sec_d) <= (0.5 * dur_d)
    if np.sum(sec_in) >= 4:
        sec_depth = max(0.0, f_out - float(np.nanmedian(f[sec_in])))
        sec_snr = float((sec_depth / sigma_out) * math.sqrt(int(np.sum(sec_in))))
    else:
        sec_snr = 0.0

    oc_mins = []
    for k_idx in np.unique(tr_idx):
        sub_m = np.abs(t - (epoch + k_idx * period)) <= (1.2 * dur_d)
        if np.sum(sub_m) >= 5:
            t_sub = t[sub_m]
            w_sub = np.maximum(0.0, f_out - f[sub_m])
            if np.sum(w_sub) > 0:
                t_cent = float(np.sum(t_sub * w_sub) / np.sum(w_sub))
                oc_mins.append((t_cent - (epoch + k_idx * period)) * 1440.0)
    ttv_rms_min = float(np.std(oc_mins)) if len(oc_mins) >= 2 else 0.0

    r_star = max(0.08, float(star.get("rad") or 1.0))
    m_star = max(0.08, float(star.get("mass") or (r_star * 0.96 if r_star < 0.65 else 1.0)))
    teff = float(star.get("Teff") or 5778.0)

    rp_re = float(r_star * math.sqrt(max(depth_true, 0.0)) * 109.076)
    p_sec = period * 86400.0
    t14_sec = dur_d * 86400.0
    g_cgs = 6.6743e-8
    sin_term = max(math.sin(math.pi * t14_sec / max(p_sec, 1.0)), 1e-4)
    a_rs_tr = max(1.5, ((1.0 + math.sqrt(max(depth_true, 1e-5))) ** 2) ** 0.5 / sin_term)
    rho_star_seager = float((3.0 * math.pi / (g_cgs * (p_sec ** 2))) * (a_rs_tr ** 3))

    p_yr = period / 365.25
    a_au = max(0.005, (m_star * (p_yr ** 2)) ** (1.0 / 3.0))
    r_star_au = (r_star * 6.957e8) / 1.495978707e11
    t_eq_k = float(teff * math.sqrt(r_star_au / (2.0 * a_au)) * ((1.0 - 0.3) ** 0.25))
    hz_status = "HZ_OPTIMISTIC" if (180.0 <= t_eq_k <= 315.0) else ("HOT" if t_eq_k > 315.0 else "COLD")

    return {
        "valid": True,
        "period_d": round(period, 6),
        "t0_btjd": round(epoch, 6),
        "duration_h": round(dur_hr, 3),
        "depth_obs_ppm": round(depth_obs * 1e6, 1),
        "depth_true_ppm": round(depth_true * 1e6, 1),
        "snr": round(snr, 2),
        "rp_re": round(rp_re, 2),
        "v_shape_ratio": round(v_shape_ratio, 3),
        "shape": shape_label,
        "odd_even_pct": round(odd_even_pct, 2),
        "odd_even_sigma": round(odd_even_sigma, 2),
        "sec_eclipse_snr": round(sec_snr, 2),
        "ttv_rms_min": round(ttv_rms_min, 2),
        "rho_star_seager": round(rho_star_seager, 3),
        "t_eq_k": round(t_eq_k, 1),
        "hz_status": hz_status,
        "phase_hr": phase_d * 24.0,
        "flux_rel": f,
        "odd_mask": (np.round((t - epoch) / period).astype(int) % 2) != 0,
        "even_mask": (np.round((t - epoch) / period).astype(int) % 2) == 0,
        "sec_phase_hr": sec_d * 24.0,
    }


def _compute_score_and_verdict(phys: dict, star: dict, dilution: float, t_star: float) -> tuple:
    reasons = []
    rp = phys["rp_re"]
    v_rat = phys["v_shape_ratio"]
    oe_sig = phys["odd_even_sigma"]
    sec_snr = phys["sec_eclipse_snr"]
    snr = phys["snr"]
    ruwe = float(star.get("RUWE") or np.nan)

    if rp > 22.0:
        reasons.append(f"REJECT_GIANT_EB (Rp={rp:.1f} Re > 22)")
    if oe_sig > 3.5 and phys["odd_even_pct"] > 22.0:
        reasons.append(f"REJECT_ODD_EVEN_EB ({phys['odd_even_pct']:.1f}%)")
    if sec_snr > 5.0:
        reasons.append(f"REJECT_SEC_ECLIPSE (SNR={sec_snr:.1f})")
    if v_rat < 0.35 and rp > 14.0:
        reasons.append(f"REJECT_V_SHAPE_EB (UV={v_rat:.2f})")
    if np.isfinite(ruwe) and ruwe > 2.2:
        reasons.append(f"WARN_HIGH_RUWE ({ruwe:.2f})")

    if any(r.startswith("REJECT_") for r in reasons):
        return 15.0, reasons[0]

    raw_pts = 45.0
    raw_pts += min(25.0, max(0.0, (snr - 7.0) * 1.6))
    raw_pts += 15.0 if v_rat >= 0.62 else (6.0 if v_rat >= 0.45 else -12.0)
    raw_pts += 10.0 if oe_sig < 2.0 else (-10.0 if oe_sig > 3.0 else 0.0)
    raw_pts += 5.0 if sec_snr < 2.5 else -12.0
    if dilution > 2.5:
        raw_pts -= 8.0

    logit = (raw_pts - 50.0) / 14.0
    prob_cal = 1.0 / (1.0 + math.exp(-logit / max(0.8, t_star)))
    score = round(float(np.clip(raw_pts * 0.65 + prob_cal * 35.0, 0.0, 100.0)), 1)

    if score >= 75.0:
        verdict = "GOLD_CANDIDATE_L3"
    elif score >= 55.0:
        verdict = "SILVER_CANDIDATE_L3"
    else:
        verdict = "LOW_SNR_REJECT_L3"
    return score, verdict


def render_5panel_diagnostic(png_main: str, png_compat: str, tic_clean: str, phys: dict, star: dict, dilution: float, neighbors: list, score: float, verdict: str):
    """Фоновый рендер 5-панельной карты L3 в deep_plots и deep_check_plots."""
    try:
        fig = plt.figure(figsize=(14.5, 8.2), dpi=135)
        fig.patch.set_facecolor("#0b101b")
        gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.25)

        def _style_ax(ax, title):
            ax.set_facecolor("#111927")
            ax.set_title(title, color="#f8fafc", fontsize=9.5, fontweight="bold", pad=6)
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#334155")

        ph = phys["phase_hr"]
        fl = (phys["flux_rel"] - 1.0) * 1e6
        win = np.abs(ph) <= max(6.0, phys["duration_h"] * 3.0)

        ax1 = fig.add_subplot(gs[0, 0])
        _style_ax(ax1, f"1. Phase-Folded Transit (P={phys['period_d']:.5f} d)")
        ax1.scatter(ph[win], fl[win], s=4, color="#38bdf8", alpha=0.45)
        ax1.axhline(0.0, color="#64748b", lw=0.9, ls="--")
        ax1.axhline(-phys["depth_obs_ppm"], color="#f43f5e", lw=1.2, ls="--")
        ax1.set_xlabel("Hours from T0", color="#94a3b8", fontsize=8)
        ax1.set_ylabel("Rel. Flux [ppm]", color="#94a3b8", fontsize=8)

        ax2 = fig.add_subplot(gs[0, 1])
        _style_ax(ax2, f"2. Odd vs Even Transits (diff={phys['odd_even_pct']:.1f}%)")
        odd_w = win & phys["odd_mask"]
        even_w = win & phys["even_mask"]
        ax2.scatter(ph[odd_w], fl[odd_w], s=5, color="#fbbf24", alpha=0.55, label="Odd")
        ax2.scatter(ph[even_w], fl[even_w], s=5, color="#34d399", alpha=0.55, label="Even")
        ax2.legend(loc="lower right", fontsize=7.5, facecolor="#1e293b", labelcolor="#f8fafc")
        ax2.set_xlabel("Hours from T0", color="#94a3b8", fontsize=8)

        ax3 = fig.add_subplot(gs[0, 2])
        _style_ax(ax3, f"3. Secondary Eclipse Phase 0.5 (SNR={phys['sec_eclipse_snr']:.2f})")
        sph = phys["sec_phase_hr"]
        swin = np.abs(sph) <= max(6.0, phys["duration_h"] * 3.0)
        ax3.scatter(sph[swin], fl[swin], s=4, color="#a855f7", alpha=0.45)
        ax3.axhline(0.0, color="#64748b", lw=0.9, ls="--")
        ax3.set_xlabel("Hours from Phase 0.5", color="#94a3b8", fontsize=8)

        ax4 = fig.add_subplot(gs[1, 0:2])
        _style_ax(ax4, f"4. RAVEN Gaia DR3 Environment (42 arcsec Aperture | Dilution={dilution:.3f}x)")
        ax4.scatter([0.0], [0.0], s=140, color="#fbbf24", marker="*", label=f"Target TIC {tic_clean}")
        circ = plt.Circle((0.0, 0.0), 42.0, color="#38bdf8", fill=False, ls="--", lw=1.0)
        ax4.add_patch(circ)
        ra0 = float(star.get("ra") or 0.0)
        dec0 = float(star.get("dec") or 0.0)
        for nb in neighbors:
            dx = (nb["ra"] - ra0) * math.cos(math.radians(dec0)) * 3600.0
            dy = (nb["dec"] - dec0) * 3600.0
            ax4.scatter([dx], [dy], s=45, color="#f43f5e", alpha=0.8)
            ax4.text(dx + 1.0, dy + 1.0, f"G={nb['gmag']}", color="#fda4af", fontsize=7)
        ax4.set_xlim(-46, 46)
        ax4.set_ylim(-46, 46)
        ax4.set_xlabel("Delta RA [arcsec]", color="#94a3b8", fontsize=8)
        ax4.set_ylabel("Delta Dec [arcsec]", color="#94a3b8", fontsize=8)

        ax5 = fig.add_subplot(gs[1, 2])
        _style_ax(ax5, "5. Astrophysics Summary Card")
        ax5.axis("off")
        summary_lines = [
            f"Target: TIC {tic_clean}",
            f"Verdict: {verdict}",
            f"Score: {score:.1f} / 100",
            f"Period: {phys['period_d']:.5f} d",
            f"Depth (true): {phys['depth_true_ppm']:.1f} ppm",
            f"Radius Rp: {phys['rp_re']:.2f} R_Earth",
            f"Shape: {phys['shape']} (UV={phys['v_shape_ratio']:.2f})",
            f"Rho* Seager: {phys['rho_star_seager']:.2f} g/cm3",
            f"Teq / HZ: {phys['t_eq_k']:.0f} K ({phys['hz_status']})",
            f"TTV RMS: {phys['ttv_rms_min']:.1f} min",
            f"Gaia 42 arcsec neighbors: {len(neighbors)} (dil={dilution:.2f}x)",
        ]
        ax5.text(0.04, 0.94, "\n".join(summary_lines), va="top", ha="left", color="#e2e8f0", fontsize=8.5, family="monospace")

        fig.suptitle(f"EXOAI HUNTER v5.0 (L3 Deep Check) — TIC {tic_clean} | {verdict} (Score {score:.1f})", color="#38bdf8", fontsize=11, fontweight="bold")
        fig.savefig(png_main, facecolor=fig.get_facecolor(), bbox_inches="tight")
        fig.savefig(png_compat, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass


def _load_target_hints(tic_clean: str) -> dict:
    hint = {}
    for fn in ("verified_registry.csv", "blind_candidates.csv", "session_new_candidates.csv", "rechecked_candidates.csv"):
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
                r = sub.iloc[-1].to_dict()
                for k, v in r.items():
                    if pd.notna(v) and str(v).strip() not in ("", "nan", "None", "—"):
                        hint[k] = v
        except Exception:
            pass
    return hint


def process_one_target(tic_clean: str, timeout_sec: float = 45.0, t_star: float = 1.57) -> dict:
    print(f"  [L3 1/5] TIC {tic_clean}: Загрузка параметров звезды и метаданных...", flush=True)
    hint = _load_target_hints(tic_clean)
    star = {
        "ra": float(hint.get("RA") or hint.get("ra") or np.nan),
        "dec": float(hint.get("Dec") or hint.get("dec") or np.nan),
        "Tmag": float(hint.get("Tmag") or hint.get("tmag") or np.nan),
        "rad": float(hint.get("R_star") or hint.get("r_star") or 1.0),
        "mass": float(hint.get("M_star") or hint.get("m_star") or 1.0),
        "Teff": float(hint.get("Teff") or hint.get("teff") or 5778.0),
        "contratio": float(hint.get("contratio") or 0.0),
        "RUWE": float(hint.get("RUWE") or hint.get("ruwe") or np.nan),
    }
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            q = GLOBAL_ROUTER.query_vizier_tic_coords(tic_clean)
            if q:
                for k in ("ra", "dec", "Tmag", "rad", "mass", "Teff", "contratio"):
                    if k in q and q[k] is not None and np.isfinite(float(q[k])):
                        star[k] = float(q[k])
        except Exception:
            pass

    print(f"  [L3 2/5] TIC {tic_clean}: Расчёт RAVEN Gaia DR3 Dilution (42 arcsec)...", flush=True)
    dilution, neighbors = compute_raven_gaia_dilution(tic_clean, star["ra"], star["dec"], star["Tmag"], star["contratio"])

    print(f"  [L3 3/5] TIC {tic_clean}: Early-Exit 1-секторная разведка TESS (Watchdog {timeout_sec:.0f}s)...", flush=True)
    s1_list = _run_with_watchdog(_fetch_tess_sectors_routed, timeout_sec, tic_clean, 1)
    if not s1_list:
        rec_fail = {"TIC": tic_clean, "Score": 0.0, "Verdict": "NO_TESS_DATA_L3"}
        WAL_STORE.upsert_l3(rec_fail)
        print(f"  [SKIP] TIC {tic_clean}: кривые блеска TESS не найдены", flush=True)
        return rec_fail

    phys_s1 = _analyze_transit_physics(s1_list[0][1], s1_list[0][2], hint, star, dilution)
    if not phys_s1.get("valid"):
        rec_inv = {"TIC": tic_clean, "Score": 0.0, "Verdict": "INVALID_TRANSIT_L3"}
        WAL_STORE.upsert_l3(rec_inv)
        return rec_inv

    if phys_s1["rp_re"] > 24.0 or (phys_s1["odd_even_sigma"] > 4.5 and phys_s1["odd_even_pct"] > 30.0):
        score_ee, verdict_ee = _compute_score_and_verdict(phys_s1, star, dilution, t_star)
        print(f"  [EARLY-EXIT] TIC {tic_clean}: отсеян на 1-м секторе ({verdict_ee}, Rp={phys_s1['rp_re']} Re)", flush=True)
        rec_ee = {
            "TIC": tic_clean,
            "RA": star["ra"],
            "Dec": star["dec"],
            "Tmag": star["Tmag"],
            "Teff": star["Teff"],
            "R_star": star["rad"],
            "period_d": phys_s1["period_d"],
            "t0_btjd": phys_s1["t0_btjd"],
            "duration_h": phys_s1["duration_h"],
            "depth_obs_ppm": phys_s1["depth_obs_ppm"],
            "depth_true_ppm": phys_s1["depth_true_ppm"],
            "snr": phys_s1["snr"],
            "rp_re": phys_s1["rp_re"],
            "v_shape_ratio": phys_s1["v_shape_ratio"],
            "shape": phys_s1["shape"],
            "odd_even_pct": phys_s1["odd_even_pct"],
            "sec_eclipse_snr": phys_s1["sec_eclipse_snr"],
            "ttv_rms_min": phys_s1["ttv_rms_min"],
            "rho_star_seager": phys_s1["rho_star_seager"],
            "t_eq_k": phys_s1["t_eq_k"],
            "hz_status": phys_s1["hz_status"],
            "raven_dilution": dilution,
            "Score": score_ee,
            "Verdict": verdict_ee,
        }
        WAL_STORE.upsert_l3(rec_ee)
        return rec_ee

    print(f"  [L3 4/5] TIC {tic_clean}: Многосекторная физика + Seager rho* + TTV + HZ...", flush=True)
    all_sec = _run_with_watchdog(_fetch_tess_sectors_routed, timeout_sec, tic_clean, 3)
    if len(all_sec) > 1:
        t_cat = np.concatenate([x[1] for x in all_sec])
        f_cat = np.concatenate([x[2] for x in all_sec])
        ord_idx = np.argsort(t_cat)
        phys = _analyze_transit_physics(t_cat[ord_idx], f_cat[ord_idx], phys_s1, star, dilution)
        if not phys.get("valid"):
            phys = phys_s1
    else:
        phys = phys_s1

    score, verdict = _compute_score_and_verdict(phys, star, dilution, t_star)

    png_main = str(DEEP_PLOTS_DIR / f"TIC_{tic_clean}_deep_check.png")
    png_compat = str(COMPAT_PLOTS_DIR / f"TIC_{tic_clean}_deep_check.png")

    print(f"  [L3 5/5] TIC {tic_clean}: Фоновый рендер 5-panel PNG + запись WAL (Score={score}, {verdict})...", flush=True)
    _PLOT_POOL.submit(render_5panel_diagnostic, png_main, png_compat, tic_clean, phys, star, dilution, neighbors, score, verdict)

    rec = {
        "TIC": tic_clean,
        "RA": star["ra"],
        "Dec": star["dec"],
        "Tmag": star["Tmag"],
        "Teff": star["Teff"],
        "R_star": star["rad"],
        "period_d": phys["period_d"],
        "t0_btjd": phys["t0_btjd"],
        "duration_h": phys["duration_h"],
        "depth_obs_ppm": phys["depth_obs_ppm"],
        "depth_true_ppm": phys["depth_true_ppm"],
        "snr": phys["snr"],
        "rp_re": phys["rp_re"],
        "v_shape_ratio": phys["v_shape_ratio"],
        "shape": phys["shape"],
        "odd_even_pct": phys["odd_even_pct"],
        "sec_eclipse_snr": phys["sec_eclipse_snr"],
        "ttv_rms_min": phys["ttv_rms_min"],
        "rho_star_seager": phys["rho_star_seager"],
        "t_eq_k": phys["t_eq_k"],
        "hz_status": phys["hz_status"],
        "raven_dilution": dilution,
        "Score": score,
        "Verdict": verdict,
        "Plot_Path": png_main,
    }

    WAL_STORE.upsert_l3(rec)
    upsert_registry_row({
        "tic_id": tic_clean,
        "session_id": SESSION_ID,
        "period": phys["period_d"],
        "epoch": phys["t0_btjd"],
        "duration_hr": phys["duration_h"],
        "depth_true_ppm": phys["depth_true_ppm"],
        "rp_true_earth": phys["rp_re"],
        "uv_ratio": phys["v_shape_ratio"],
        "odd_even_pct": phys["odd_even_pct"],
        "sec_snr": phys["sec_eclipse_snr"],
        "ttv_rms_min": phys["ttv_rms_min"],
        "rho_star_seager": phys["rho_star_seager"],
        "t_eq_k": phys["t_eq_k"],
        "hz_status": phys["hz_status"],
        "deep_score": score,
        "final_verdict": verdict,
    })

    print(f"  [ГОТОВО L3] TIC {tic_clean} | Rp={phys['rp_re']:.2f} Re | SNR={phys['snr']:.1f} | Score={score:.1f} | {verdict}", flush=True)
    return rec


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 — Level L3 Deep Check + Watchdog + RAVEN")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--only-new", action="store_true", help="Only process candidates from current session")
    parser.add_argument("--limit", type=int, default=50, help="Max candidates in batch mode")
    parser.add_argument("--timeout", type=float, default=45.0, help="Hard Watchdog timeout per target (sec)")
    args = parser.parse_args()

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    t_star = _load_temperature_star()
    print(f"[L3-DEEP] Старт Deep Check v5.0 (Watchdog={args.timeout:.0f}s, ExoNet T*={t_star:.3f})...", flush=True)

    try:
        if args.tic:
            tic_clean = normalize_tic(args.tic)
            print(f"PROGRESS: 15% | [L3] Проверка TIC {tic_clean}", flush=True)
            try:
                process_one_target(tic_clean, timeout_sec=args.timeout, t_star=t_star)
            except WatchdogTimeoutError as we:
                print(f"  [TIMEOUT-SKIP] TIC {tic_clean}: {we}", flush=True)
                _record_retry_queue(tic_clean, str(we))
            print("PROGRESS: 100% | [L3] Проверка завершена.", flush=True)
        else:
            src_csv = RESULTS_DIR / "session_new_candidates.csv" if (args.only_new and (RESULTS_DIR / "session_new_candidates.csv").exists()) else (RESULTS_DIR / "rechecked_candidates.csv")
            if not src_csv.exists():
                src_csv = RESULTS_DIR / "blind_candidates.csv"
            if not src_csv.exists():
                print("[L3-DEEP] Входная очередь пуста. Укажите --tic или запустите L1/L2.", flush=True)
            else:
                df = pd.read_csv(src_csv, on_bad_lines="skip")
                tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id")), None)
                if tcol:
                    tics = list(dict.fromkeys(normalize_tic(x) for x in df[tcol].dropna().tolist() if normalize_tic(x)))[:max(1, args.limit)]
                    for idx, tid in enumerate(tics, start=1):
                        pct = int((idx / len(tics)) * 100)
                        print(f"PROGRESS: {pct}% | [L3 {idx}/{len(tics)}] Проверка TIC {tid}", flush=True)
                        try:
                            process_one_target(tid, timeout_sec=args.timeout, t_star=t_star)
                        except WatchdogTimeoutError as we:
                            print(f"  [TIMEOUT-SKIP] TIC {tid}: {we}", flush=True)
                            _record_retry_queue(tid, str(we))
                        except Exception as exc:
                            print(f"  [WARN] Ошибка на TIC {tid}: {exc}", flush=True)
                    print(f"PROGRESS: 100% | [L3] Обработано целей: {len(tics)}", flush=True)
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
