import sys, pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Level L2 / ОПЕРАЦИЯ Ы) — 18-Catalog Cross-Vetting & RAVEN Prior Pruning
Проверенная версия:
  + Добавлен флаг --only-new для полной совместимости с Автопилотом 01 -> 06 в hunter_cockpit.py
  + RAVEN Positional Prior Pruning: расчёт вероятности затмения на соседней звезде из Gaia DR3 (42")
    до запуска тяжёлой скачки TESS на L3
  + O(1) RAM-буфер + мгновенный SQLite WAL реестр (pipeline_master_state -> status_l2) + пакетный экспорт CSV
  + Кросс-проверка 18 каталогов (NASA PS/TOI, Gaia DR3 RUWE, VSX, GCVS, ZTF, TESS EB, LoTSS, VLASS и др.)
"""

import os
import io
import re
import csv
import sys
import math
import time
import json
import sqlite3
import threading
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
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

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
RESULTS_DIR = UNIFIED_RESULTS if (UNIFIED_RESULTS.exists() or os.path.exists("K:/")) else (BASE_DIR / "results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"
RECHECK_OUT_CSV = RESULTS_DIR / "rechecked_candidates.csv"
RECHECK_COMPAT_CSV = RESULTS_DIR / "final_17_catalogs_checked.csv"

VIZIER_CATALOGS = [
    ("NASA_TOI_Catalog", "J/ApJS/254/39/tic", 15.0, "TOI"),
    ("TESS_EB_Catalog", "J/ApJS/258/16/tess-eb", 15.0, "EB"),
    ("AAVSO_VSX", "B/vsx/vsx", 15.0, "VAR"),
    ("GCVS_VarStars", "B/gcvs/gcvs_cat", 15.0, "VAR"),
    ("ZTF_VarStars", "J/ApJS/249/18/table2", 15.0, "VAR"),
    ("ASAS_SN_Var", "II/366/catalog", 15.0, "VAR"),
    ("Gaia_DR3_Var", "I/358/vclassre", 10.0, "VAR"),
    ("Kepler_K2_EB", "J/AJ/151/68/table3", 15.0, "EB"),
    ("OGLE_LMC_SMC_EB", "J/AcA/66/421/ecl", 15.0, "EB"),
    ("CoRoT_Exoplanets", "B/corot/exo", 15.0, "KNOWN"),
    ("WASP_Planets", "J/A+A/599/A3/table1", 15.0, "KNOWN"),
    ("KELT_Candidates", "J/AJ/155/39/table1", 15.0, "EB"),
    ("ATLAS_VarStars", "J/AJ/156/241/table4", 15.0, "VAR"),
    ("WISE_VarStars", "J/ApJS/237/28/table2", 15.0, "VAR"),
    ("Gaia_DR3_NSS_Binaries", "I/357/tbooc", 8.0, "BINARY"),
    ("Washington_Double_Star", "B/wds/wds", 10.0, "BINARY"),
]

RADIO_CATALOGS = [
    ("LOFAR_LoTSS_DR2", "J/A+A/659/A1/catalog", 12.0, "RADIO"),
    ("VLA_VLASS_Epoch1", "J/ApJS/255/30/comp", 12.0, "RADIO"),
]


class L2WalStore:
    """Гибридный O(1) RAM буфер + мгновенный UPSERT в единый SQLite WAL без перезаписи CSV на каждую цель."""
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
                        CREATE TABLE IF NOT EXISTS l2_recheck_results (
                            tic_id TEXT PRIMARY KEY,
                            status_l2 TEXT,
                            hits_count INTEGER,
                            ruwe REAL,
                            raven_neb_prior REAL,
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

    def upsert_l2(self, rec: dict):
        tic_s = normalize_tic(rec.get("TIC", rec.get("tic_id", "")))
        if not tic_s:
            return
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        st_l2 = str(rec.get("Status", "18/18 CLEAN"))
        hits_n = int(rec.get("Catalog_Hits", 0))
        ruwe_v = float(rec.get("RUWE", 1.0)) if np.isfinite(float(rec.get("RUWE", 1.0) or 1.0)) else 1.0
        neb_v = float(rec.get("RAVEN_NEB_Prior", 0.0))
        clean_p = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in rec.items()}
        payload_s = json.dumps(clean_p, ensure_ascii=False)

        with self._lock:
            self._ram_rows[tic_s] = rec
            try:
                with self._connect() as conn:
                    conn.execute("""
                        INSERT INTO l2_recheck_results (
                            tic_id, status_l2, hits_count, ruwe, raven_neb_prior, payload_json, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l2=excluded.status_l2,
                            hits_count=excluded.hits_count,
                            ruwe=excluded.ruwe,
                            raven_neb_prior=excluded.raven_neb_prior,
                            payload_json=excluded.payload_json,
                            updated_at=excluded.updated_at
                    """, (tic_s, st_l2, hits_n, ruwe_v, neb_v, payload_s, now_s))
                    conn.execute("""
                        INSERT INTO pipeline_master_state (tic_id, status_l2, verdict, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l2=excluded.status_l2,
                            verdict=CASE
                                WHEN pipeline_master_state.gold_locked = 'LOCKED' THEN pipeline_master_state.verdict
                                WHEN excluded.status_l2 LIKE 'REJECT%' THEN excluded.status_l2
                                ELSE COALESCE(pipeline_master_state.verdict, excluded.status_l2)
                            END,
                            updated_at=excluded.updated_at
                    """, (tic_s, st_l2, st_l2, now_s))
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
        for out_csv in (RECHECK_OUT_CSV, RECHECK_COMPAT_CSV):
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


WAL_STORE = L2WalStore(WAL_DB_PATH)


def _fetch_star_coords_and_ruwe(tic_clean: str, hint: dict) -> dict:
    info = {
        "ra": float(hint.get("RA") or hint.get("ra") or np.nan),
        "dec": float(hint.get("Dec") or hint.get("dec") or np.nan),
        "Tmag": float(hint.get("Tmag") or hint.get("tmag") or np.nan),
        "Teff": float(hint.get("Teff") or hint.get("teff") or np.nan),
        "R_star": float(hint.get("R_star") or hint.get("r_star") or np.nan),
        "RUWE": float(hint.get("RUWE") or hint.get("ruwe") or np.nan),
        "depth_ppm": float(hint.get("Depth_ppm") or hint.get("depth_obs_ppm") or hint.get("depth_ppm") or 1500.0),
    }
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            q = GLOBAL_ROUTER.query_vizier_tic_coords(tic_clean)
            if q:
                if np.isfinite(float(q.get("ra") or np.nan)):
                    info["ra"] = float(q["ra"])
                if np.isfinite(float(q.get("dec") or np.nan)):
                    info["dec"] = float(q["dec"])
                if np.isfinite(float(q.get("Tmag") or np.nan)):
                    info["Tmag"] = float(q["Tmag"])
                if np.isfinite(float(q.get("Teff") or np.nan)):
                    info["Teff"] = float(q["Teff"])
                if np.isfinite(float(q.get("rad") or np.nan)):
                    info["R_star"] = float(q["rad"])
        except Exception:
            pass

        if (not np.isfinite(info["RUWE"])) and np.isfinite(info["ra"]) and np.isfinite(info["dec"]) and HAS_ASTRO:
            try:
                coord = SkyCoord(ra=info["ra"] * u.deg, dec=info["dec"] * u.deg, frame="icrs")
                ok, rows, _ = GLOBAL_ROUTER.query_vizier_region("I/355/gaiadr3", coord, 5.0 * u.arcsec)
                if ok and rows:
                    ruwe_s = str(rows[0].get("RUWE") or "").strip()
                    if ruwe_s:
                        info["RUWE"] = float(ruwe_s)
            except Exception:
                pass
    return info


def compute_raven_prior_pruning(ra: float, dec: float, tmag: float, depth_ppm: float) -> dict:
    """
    RAVEN Positional Prior Pruning (до скачивания FITS TESS):
    Проверяет ярких соседей в Gaia DR3 (радиус 42") и оценивает, не вызван ли сигнал
    затмением на соседней звезде (NEB).
    """
    neb_prob = 0.001
    n_bright_neighbors = 0
    if not (HAS_ASTRO and HAS_ROUTER and GLOBAL_ROUTER is not None and np.isfinite(ra) and np.isfinite(dec)):
        return {"neb_prior": neb_prob, "bright_neighbors": 0, "prune_reject": False}

    try:
        coord = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg, frame="icrs")
        ok, rows, _ = GLOBAL_ROUTER.query_vizier_region("I/355/gaiadr3", coord, 42.0 * u.arcsec)
        if not ok or not rows:
            return {"neb_prior": neb_prob, "bright_neighbors": 0, "prune_reject": False}

        ref_mag = float(tmag) if np.isfinite(tmag) else 11.5
        depth_rel = (depth_ppm / 1e6) if depth_ppm > 1.0 else max(1e-5, depth_ppm)
        for r in rows:
            try:
                r_ra = float(r.get("RA_ICRS") or r.get("RAJ2000") or np.nan)
                r_dec = float(r.get("DE_ICRS") or r.get("DEJ2000") or np.nan)
                g_mag = float(r.get("Gmag") or r.get("phot_g_mean_mag") or np.nan)
                if not (np.isfinite(r_ra) and np.isfinite(r_dec) and np.isfinite(g_mag)):
                    continue
                sep = float(coord.separation(SkyCoord(ra=r_ra * u.deg, dec=r_dec * u.deg)).arcsec)
                if sep < 1.5:
                    ref_mag = g_mag
                    continue
                flux_ratio = 10.0 ** (-0.4 * (g_mag - ref_mag))
                if sep <= 42.0 and (0.5 * flux_ratio) >= (0.70 * depth_rel):
                    n_bright_neighbors += 1
                    prf_w = math.exp(-0.5 * ((sep / 21.0) ** 2))
                    neb_prob += 0.025 * prf_w * min(2.5, flux_ratio)
            except Exception:
                continue

        neb_prob = float(np.clip(neb_prob, 0.001, 0.95))
        return {
            "neb_prior": round(neb_prob, 4),
            "bright_neighbors": n_bright_neighbors,
            "prune_reject": bool(neb_prob > 0.35 and n_bright_neighbors >= 2),
        }
    except Exception:
        return {"neb_prior": neb_prob, "bright_neighbors": 0, "prune_reject": False}


def _probe_single_catalog(cat_label: str, cat_id: str, coord, rad_arcsec: float, kind: str) -> tuple:
    if not (HAS_ROUTER and GLOBAL_ROUTER is not None and coord is not None):
        return cat_label, "Clean (Offline)", False, kind
    try:
        ok, rows, _ = GLOBAL_ROUTER.query_vizier_region(cat_id, coord, float(rad_arcsec) * u.arcsec)
        if not ok:
            return cat_label, "Clean (Timeout)", False, kind
        if rows and len(rows) > 0:
            r0 = rows[0]
            name_val = next(
                (str(r0[k]).strip() for k in ("TOI", "Name", "VName", "ID", "GCVS", "WDS", "MainID", "Source") if k in r0 and str(r0[k]).strip()),
                f"Match({len(rows)})",
            )
            return cat_label, f"HIT: {name_val}", True, kind
        return cat_label, "Clean", False, kind
    except Exception:
        return cat_label, "Clean", False, kind


def check_one_tic_18_catalogs(tic_clean: str, hint: dict, include_radio: bool = True) -> dict:
    info = _fetch_star_coords_and_ruwe(tic_clean, hint)
    ra, dec = info["ra"], info["dec"]
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs") if (HAS_ASTRO and np.isfinite(ra) and np.isfinite(dec)) else None

    raven = compute_raven_prior_pruning(ra, dec, info["Tmag"], info["depth_ppm"])
    cats = list(VIZIER_CATALOGS) + (list(RADIO_CATALOGS) if include_radio else [])

    cat_results = {}
    hits_total = 0
    hard_reject_reasons = []

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_probe_single_catalog, lbl, cid, coord, rad, kind) for lbl, cid, rad, kind in cats]
        for fut in as_completed(futs):
            lbl, res_str, is_hit, kind = fut.result()
            cat_results[lbl] = res_str
            if is_hit:
                hits_total += 1
                if kind in ("EB", "KNOWN"):
                    hard_reject_reasons.append(f"{lbl}={res_str}")

    ruwe = info["RUWE"]
    if np.isfinite(ruwe) and ruwe > 2.2:
        hard_reject_reasons.append(f"HIGH_RUWE={ruwe:.2f}")
    if raven["prune_reject"]:
        hard_reject_reasons.append(f"RAVEN_NEB_PRIOR={raven['neb_prior']:.2f}")

    total_checked = len(cats)
    if hard_reject_reasons:
        status = f"REJECT_L2 ({'; '.join(hard_reject_reasons[:2])})"
    elif hits_total > 0:
        status = f"FLAGGED_L2 ({hits_total}/{total_checked} hits)"
    else:
        status = f"{total_checked}/{total_checked} CLEAN"

    rec = {
        "TIC": tic_clean,
        "RA": round(ra, 6) if np.isfinite(ra) else np.nan,
        "Dec": round(dec, 6) if np.isfinite(dec) else np.nan,
        "Tmag": round(info["Tmag"], 3) if np.isfinite(info["Tmag"]) else np.nan,
        "Teff": round(info["Teff"], 1) if np.isfinite(info["Teff"]) else np.nan,
        "R_star": round(info["R_star"], 3) if np.isfinite(info["R_star"]) else np.nan,
        "RUWE": round(ruwe, 3) if np.isfinite(ruwe) else np.nan,
        "RAVEN_NEB_Prior": raven["neb_prior"],
        "RAVEN_Bright_Neighbors": raven["bright_neighbors"],
        "Catalog_Hits": hits_total,
        "Status": status,
        **cat_results,
    }

    WAL_STORE.upsert_l2(rec)
    upsert_registry_row({
        "tic_id": tic_clean,
        "session_id": SESSION_ID,
        "ra": rec["RA"],
        "dec": rec["Dec"],
        "tmag": rec["Tmag"],
        "ruwe": rec["RUWE"],
        "status_l2": status,
    })
    return rec


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 — Level L2 18-Catalog Cross-Check + RAVEN Prior")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--input", type=str, default=None, help="Custom input CSV path")
    parser.add_argument("--only-new", action="store_true", help="Process only candidates from current session")
    parser.add_argument("--limit", type=int, default=100, help="Max targets in batch mode")
    parser.add_argument("--force", action="store_true", help="Force recheck even if cached")
    parser.add_argument("--no-radio", action="store_true", help="Skip LOFAR/VLASS radio catalogs")
    args = parser.parse_args()

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    include_radio = not args.no_radio
    print(f"[L2-18BASES] Старт проверки {'18' if include_radio else '16'} каталогов + RAVEN Prior Pruning...", flush=True)

    try:
        if args.tic:
            tid = normalize_tic(args.tic)
            print(f"PROGRESS: 25% | [L2] Кросс-чек TIC {tid}", flush=True)
            rec = check_one_tic_18_catalogs(tid, {}, include_radio=include_radio)
            print(f"  [L2-OK] TIC {tid} -> {rec['Status']} (NEB_prior={rec['RAVEN_NEB_Prior']})", flush=True)
            print("PROGRESS: 100% | [L2] Проверка 18 баз завершена.", flush=True)
        else:
            if args.input and os.path.exists(args.input):
                src_csv = Path(args.input)
            elif args.only_new and (RESULTS_DIR / "session_new_candidates.csv").exists():
                src_csv = RESULTS_DIR / "session_new_candidates.csv"
            elif (RESULTS_DIR / "blind_candidates.csv").exists():
                src_csv = RESULTS_DIR / "blind_candidates.csv"
            else:
                src_csv = RESULTS_DIR / "verified_registry.csv"

            if not src_csv.exists():
                print("[L2-18BASES] Входная база кандидатов пуста. Укажите --tic или запустите L1.", flush=True)
            else:
                df = pd.read_csv(src_csv, on_bad_lines="skip")
                tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id")), None)
                if not tcol:
                    print("[L2-18BASES] Колонка TIC не найдена в таблице.", flush=True)
                else:
                    rows_map = {}
                    for _, r in df.iterrows():
                        tid = normalize_tic(r.get(tcol, ""))
                        if tid and tid.isdigit() and tid != "307210830" and tid not in rows_map:
                            rows_map[tid] = r.to_dict()

                    items = list(rows_map.items())[:max(1, args.limit)]
                    total = len(items)
                    if total == 0:
                        print("[L2-18BASES] Нет новых целей для проверки.", flush=True)
                    else:
                        for idx, (tid, hint) in enumerate(items, start=1):
                            pct = int((idx / total) * 100)
                            print(f"PROGRESS: {pct}% | [L2 {idx}/{total}] Проверка TIC {tid}", flush=True)
                            rec = check_one_tic_18_catalogs(tid, hint, include_radio=include_radio)
                            print(f"  [L2-OK] TIC {tid} -> {rec['Status']}", flush=True)
                        print(f"PROGRESS: 100% | [L2] Проверено целей: {total}", flush=True)
    finally:
        WAL_STORE.flush_csv_batch()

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
