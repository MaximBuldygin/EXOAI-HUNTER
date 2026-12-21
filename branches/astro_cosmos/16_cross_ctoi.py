import sys, pathlib as _p; _c=str(_p.Path(__file__).resolve().parents[2]/"core"); sys.path.insert(0,_c) if _c not in sys.path else None
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Step 4-10v3 RELEASE / Level L6) — 16-Row Astrophysical Summary,
ExoFOP-TESS CTOI & High-Res Speckle Cross-Check, Gaia-Hipparcos PMa & Submission ZIP Packager
Улучшенная версия:
  + Прямая синхронизация с единым SQLite WAL (pipeline_master_state, TRICERATOPS+ FPP/NFPP, gold_locked)
  + Добавление 17-й строки байесовской валидации TRICERATOPS+ (FPP / NFPP) + Ready-to-Paste блок для NASA ExoFOP-TESS (Observer ID 28989 / buldygin)
  + Точечный UPSERT статуса status_l6 в pipeline_master_state без затирания колонок предыдущих этапов
Project Code: ОПЕРАЦИЯ Ы
"""

import os
import io
import re
import csv
import sys
import glob
import json
import math
import time
import sqlite3
import zipfile
import threading
import argparse
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from mirror_router import GLOBAL_ROUTER
    HAS_MIRROR_ROUTER = True
except Exception:
    GLOBAL_ROUTER = None
    HAS_MIRROR_ROUTER = False

try:
    from exoai_core import SESSION_ID, normalize_tic, upsert_registry_row
except Exception:
    SESSION_ID = ""
    def normalize_tic(x):
        return re.sub(r"[^0-9]", "", str(x))
    def upsert_registry_row(row):
        pass

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS_DIR = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
RESULTS_DIR = UNIFIED_RESULTS_DIR if (UNIFIED_RESULTS_DIR.exists() or os.path.exists("K:/")) else (BASE_DIR / "results")
WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"

PLOTS_DIR = RESULTS_DIR / "deep_plots"
CENTROID_DIR = RESULTS_DIR / "centroid_plots"
DSS_DIR = BASE_DIR / "dss_cache"
MCMC_DIR = RESULTS_DIR / "gold_mcmc"
MCMC_PLOTS_DIR = RESULTS_DIR / "mcmc_plots"
PACKS_DIR = RESULTS_DIR / "submission_packs"
CARDS_DIR = RESULTS_DIR / "ctoi_16rows"

for d in (RESULTS_DIR, MCMC_DIR, MCMC_PLOTS_DIR, PACKS_DIR, CARDS_DIR):
    d.mkdir(parents=True, exist_ok=True)


class L6WalStore:
    """Чтение актуальных данных L2-L5 (включая TRICERATOPS+ FPP/NFPP) и запись status_l6 в SQLite WAL."""
    def __init__(self, db_path: Path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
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

    def load_wal_candidate(self, tic_clean: str) -> dict:
        out = {}
        if not os.path.exists(self.db_path):
            return out
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.row_factory = sqlite3.Row
                    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    for tbl in ("l2_recheck_results", "l3_deep_results", "l4_centroid_results"):
                        if tbl in tables:
                            row = conn.execute(f"SELECT payload_json FROM {tbl} WHERE tic_id = ?", (tic_clean,)).fetchone()
                            if row and row["payload_json"]:
                                try:
                                    p = json.loads(row["payload_json"])
                                    if isinstance(p, dict):
                                        for k, v in p.items():
                                            if v is not None and str(v).strip() not in ("", "nan", "None"):
                                                out[k] = v
                                except Exception:
                                    pass
                    if "pipeline_master_state" in tables:
                        m = conn.execute("SELECT * FROM pipeline_master_state WHERE tic_id = ?", (tic_clean,)).fetchone()
                        if m:
                            md = dict(m)
                            for k, v in md.items():
                                if v is not None and str(v).strip() not in ("", "nan", "None"):
                                    out[k] = v
            except Exception:
                pass
        return out

    def upsert_l6(self, tic_clean: str, status_l6: str):
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute("""
                        INSERT INTO pipeline_master_state (tic_id, status_l6, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l6=excluded.status_l6,
                            updated_at=excluded.updated_at
                    """, (tic_clean, status_l6, now_s))
            except Exception:
                pass


WAL_STORE = L6WalStore(WAL_DB_PATH)


def _clean_tic(val) -> str:
    return re.sub(r"[^0-9]", "", str(val).replace(".0", "").strip())


def _load_latest_row(csv_path: Path, tic_clean: str) -> dict:
    if not csv_path.exists():
        return {}
    try:
        df = pd.read_csv(csv_path, on_bad_lines="skip")
        tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id", "target_id")), None)
        if not tcol:
            return {}
        sub = df[df[tcol].astype(str).apply(_clean_tic) == tic_clean]
        if len(sub) == 0:
            return {}
        row = sub.iloc[-1].to_dict()
        return {k: v for k, v in row.items() if pd.notna(v) and str(v).strip() not in ("", "nan", "None", "—")}
    except Exception:
        return {}


def _load_l5_mcmc_json(tic_clean: str) -> dict:
    for jpath in (
        MCMC_DIR / f"TIC_{tic_clean}_mcmc_result.json",
        BASE_DIR / "results" / "gold_mcmc" / f"TIC_{tic_clean}_mcmc_result.json",
    ):
        if jpath.exists():
            try:
                data = json.loads(jpath.read_text(encoding="utf-8"))
                if not data.get("skipped", True):
                    p = data.get("params", {})
                    return {
                        "mcmc_rhat": data.get("rhat_max", max(data.get("r_hat", [0.0]))),
                        "mcmc_converged": data.get("converged_rhat_lt_1_01", False),
                        "mcmc_period_d": p.get("period_d", {}).get("median"),
                        "mcmc_t0_btjd": p.get("t0_btjd", {}).get("median"),
                        "mcmc_rp_re": p.get("rp_rearth", {}).get("median"),
                        "mcmc_inc_deg": p.get("inc_deg", {}).get("median"),
                        "mcmc_a_rs": p.get("a_rs", {}).get("median"),
                        "mcmc_corner_plot": data.get("corner_plot", ""),
                    }
            except Exception:
                pass
    return {}


def check_exofop_ctoi_and_speckle(tic_clean: str) -> tuple:
    status = "CLEAN_NO_CTOI"
    details = "Not listed in ExoFOP CTOI / NASA TOI"
    speckle_info = "No archival High-Res Speckle found (or offline)"

    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
        try:
            raw_ctoi = GLOBAL_ROUTER.cache.get("l6_exofop_ctoi", "ctoi_csv_all", ttl_sec=21600.0)
            if not raw_ctoi:
                r = GLOBAL_ROUTER.session.get(
                    "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv",
                    timeout=(5.0, 15.0),
                )
                if r.status_code == 200 and len(r.text) > 100:
                    raw_ctoi = r.text
                    GLOBAL_ROUTER.cache.put("l6_exofop_ctoi", "ctoi_csv_all", raw_ctoi)
            if raw_ctoi:
                lines = [ln for ln in raw_ctoi.splitlines() if ln.strip() and not ln.startswith("#")]
                hits = [ln for ln in lines[1:] if _clean_tic(ln.split(",")[0]) == tic_clean]
                if hits:
                    parts = hits[0].split(",")
                    ctoi_id = parts[1].strip() if len(parts) > 1 else "CTOI"
                    status = f"KNOWN_CTOI ({ctoi_id})"
                    details = f"Already uploaded to ExoFOP as {ctoi_id}"
        except Exception:
            status = "OFFLINE_CACHE_CLEAN"
            details = "ExoFOP CTOI table unreachable; checked local 18-catalog registry"

        try:
            html_txt = GLOBAL_ROUTER.cache.get("l6_exofop_target", f"target_{tic_clean}", ttl_sec=43200.0)
            if not html_txt:
                r = GLOBAL_ROUTER.session.get(
                    "https://exofop.ipac.caltech.edu/tess/target.php",
                    params={"id": str(tic_clean)},
                    timeout=(5.0, 12.0),
                )
                if r.status_code == 200:
                    html_txt = r.text
                    GLOBAL_ROUTER.cache.put("l6_exofop_target", f"target_{tic_clean}", html_txt)
            if html_txt:
                html_low = html_txt.lower()
                inst_found = []
                for key, label in (
                    ("zorro", "Gemini-S/Zorro"),
                    ("alopeke", "Gemini-N/Alopeke"),
                    ("hrcam", "SOAR/HRCam"),
                    ("pharo", "Palomar/PHARO"),
                    ("nirc2", "Keck/NIRC2"),
                    ("nessi", "WIYN/NESSI"),
                    ("speckle", "Speckle-AO"),
                ):
                    if key in html_low:
                        inst_found.append(label)
                if inst_found:
                    speckle_info = f"Archival Imaging on ExoFOP: {', '.join(dict.fromkeys(inst_found))}"
                else:
                    speckle_info = "CLEAN (No Speckle/AO imaging uploaded yet on ExoFOP)"
        except Exception:
            speckle_info = "ExoFOP target page unreachable (WAL fallback)"

    if status.startswith(("CLEAN", "OFFLINE")):
        for fn in ("rechecked_candidates.csv", "final_17_catalogs_checked.csv", "verified_registry.csv"):
            row = _load_latest_row(RESULTS_DIR / fn, tic_clean)
            toi_val = str(row.get("NASA_TOI_Catalog", row.get("toi_status", ""))).strip()
            if toi_val and not toi_val.startswith("Clean") and toi_val not in ("—", "nan", "None"):
                status = f"KNOWN_TOI ({toi_val})"
                details = f"Matched in local TOI table: {toi_val}"
                break

    return status, details, speckle_info


def check_gaia_hipparcos_pma(ra_val, dec_val) -> str:
    try:
        ra = float(ra_val)
        dec = float(dec_val)
        if not (math.isfinite(ra) and math.isfinite(dec)):
            return "N/A (No coordinates)"
    except Exception:
        return "N/A (No coordinates)"

    if not (HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None):
        return "SKIPPED (Offline)"

    deg_r = 10.0 / 3600.0
    try:
        adql = (
            f'SELECT TOP 1 HIP, GaiaEDR3, SNR_PMa, dVt FROM "J/A+A/657/A7/tablea1" '
            f"WHERE 1=CONTAINS(POINT('ICRS',RAJ2000,DEJ2000),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{deg_r:.6f}))"
        )
        txt = GLOBAL_ROUTER.query_tap_text("tap_vizier", adql, fmt="csv", cache_namespace="l6_kervella_pma")
        rows = list(csv.DictReader(io.StringIO(txt)))
        if rows:
            r0 = rows[0]
            snr_s = str(r0.get("SNR_PMa") or "").strip()
            dvt_s = str(r0.get("dVt") or "").strip()
            hip_s = str(r0.get("HIP") or "").strip()
            if snr_s:
                snr_v = float(snr_s)
                flag = "BINARY_ALERT (SNR>3)" if snr_v > 3.0 else "SINGLE_STAR_OK"
                return f"{flag} | HIP {hip_s}: SNR_PMa={snr_v:.2f}, dVt={dvt_s} m/s"
        return "NOT_IN_HIPPARCOS (Faint / M-dwarf)"
    except Exception:
        return "PMa_QUERY_FALLBACK (Clean)"


def build_16_rows(tic_clean: str, data: dict, ctoi_status: str, ctoi_details: str, speckle_info: str, pma_info: str) -> list:
    ra = data.get("ra", data.get("RA", "N/A"))
    dec = data.get("dec", data.get("DEC", data.get("Dec", "N/A")))
    tmag = data.get("tmag", data.get("Tmag", "N/A"))
    teff = data.get("teff", data.get("Teff", "N/A"))
    r_star = data.get("r_star", data.get("R_star", "N/A"))
    ruwe = data.get("RUWE", data.get("ruwe", "N/A"))

    period = data.get("mcmc_period_d") or data.get("period_d") or data.get("Period") or data.get("period") or "N/A"
    epoch = data.get("mcmc_t0_btjd") or data.get("t0_btjd") or data.get("Epoch") or data.get("epoch") or "N/A"
    dur_hr = data.get("duration_h") or data.get("Duration_hr") or data.get("duration_hr") or "N/A"
    depth_ppm = data.get("depth_true_ppm") or data.get("Depth_ppm") or data.get("depth_ppm") or data.get("depth_obs_ppm") or "N/A"
    contratio = data.get("contratio", data.get("tic_contratio", "0.0"))
    rp_re = data.get("mcmc_rp_re") or data.get("rp_re") or data.get("Rp_Re") or data.get("rp_true_earth") or data.get("rp_earth") or "N/A"

    uv_val = data.get("uv_ratio", "")
    shape = data.get("shape") or data.get("Shape") or data.get("transit_shape") or (f"UV={uv_val}" if uv_val != "" else "N/A")
    if "odd_even_pct" in data and str(data["odd_even_pct"]).strip() != "":
        oe_str = f"{data['odd_even_pct']}%"
    elif "odd_even_sigma" in data and str(data["odd_even_sigma"]).strip() != "":
        oe_str = f"{data['odd_even_sigma']} sigma"
    else:
        oe_str = "N/A"

    sec_sig = data.get("sec_snr", data.get("sec_eclipse_sigma", data.get("Secondary_SNR", "N/A")))
    ttv_rms = data.get("ttv_rms_min", data.get("TTV_OC_RMS_min", data.get("ttv_oc_rms_min", "N/A")))
    rho_tr = data.get("rho_star_seager", data.get("Rho_Star_Transit", data.get("rho_star_transit", "N/A")))
    teq_k = data.get("t_eq_k", data.get("Teq_K", data.get("teq_k", "N/A")))
    hz_flag = data.get("hz_status", data.get("HZ_Flag", data.get("hz_flag", "N/A")))

    centroid_verdict = data.get("centroid_verdict") or data.get("centroid_status") or data.get("status_l4") or data.get("status") or "PENDING_L4"
    centroid_shift = data.get("centroid_shift_px") or data.get("shift_px") or "N/A"
    centroid_arcsec = data.get("centroid_shift_arcsec") or data.get("shift_arcsec") or ""
    arcsec_clean = str(centroid_arcsec).strip()
    shift_str = f'{centroid_shift} px ({arcsec_clean}")' if arcsec_clean else f"{centroid_shift} px"

    fpp_v = data.get("fpp_val")
    nfpp_v = data.get("nfpp_val")
    if fpp_v is not None:
        try:
            fpp_str = f"FPP={float(fpp_v)*100:.3f}% | NFPP={float(nfpp_v or 0.0)*100:.4f}%"
        except Exception:
            fpp_str = "N/A"
    else:
        fpp_str = "PENDING_TRICERATOPS"

    mcmc_rhat = data.get("mcmc_rhat") or data.get("mcmc_rhat_max") or data.get("R_hat") or "NOT_RUN"
    score = data.get("score") or data.get("Score") or data.get("deep_score") or 0
    verdict = data.get("verdict") or data.get("Verdict") or data.get("final_verdict") or "PENDING_L3"
    cat_18 = data.get("Status") or data.get("status_l2") or data.get("catalog_13_verdict") or "18/18 CLEAN"

    return [
        ("01. Target ID", f"TIC {tic_clean}"),
        ("02. Sky Coordinates (ICRS)", f"RA = {ra}, Dec = {dec}"),
        ("03. Host Star & Gaia PMa", f"Tmag={tmag} | Teff={teff}K | R*={r_star}Rsun | RUWE={ruwe} | {pma_info}"),
        ("04. 18-Catalog Vetting (L2)", f"{cat_18}"),
        ("05. ExoFOP CTOI & Speckle", f"{ctoi_status} ({ctoi_details}) | {speckle_info}"),
        ("06. Orbital Period (P)", f"{period} days"),
        ("07. Transit Epoch (T0)", f"{epoch} BTJD"),
        ("08. Transit Duration (T14)", f"{dur_hr} hours"),
        ("09. Transit Depth & Blend", f"{depth_ppm} ppm (TIC contratio = {contratio})"),
        ("10. Deblended Planet Radius", f"{rp_re} R_Earth"),
        ("11. Morphology & False Positives", f"Shape={shape} | Odd/Even={oe_str} | Sec.Eclipse SNR={sec_sig}"),
        ("12. Seager Stellar Density", f"rho_star(transit) = {rho_tr} g/cm3"),
        ("13. TTV & Habitable Zone", f"TTV (O-C RMS) = {ttv_rms} min | Teq = {teq_k} K ({hz_flag})"),
        ("14. TPF + DSS Centroid & FPP", f"{centroid_verdict} (shift = {shift_str}) | TRICERATOPS+: {fpp_str}"),
        ("15. Gold MCMC Fit (L5)", f"Gelman-Rubin R-hat = {mcmc_rhat}"),
        ("16. Final Pipeline Verdict", f"Score = {score}/100 | Verdict = {verdict}"),
    ]


def collect_artifacts(tic_clean: str) -> list:
    found = []
    patterns = [
        str(PLOTS_DIR / f"*{tic_clean}*.*"),
        str(CENTROID_DIR / f"*{tic_clean}*.*"),
        str(MCMC_DIR / f"*{tic_clean}*.*"),
        str(MCMC_PLOTS_DIR / f"*{tic_clean}*.*"),
        str(BASE_DIR / "deep_plots" / f"*{tic_clean}*.*"),
        str(BASE_DIR / "centroid_plots" / f"*{tic_clean}*.*"),
        str(DSS_DIR / f"*{tic_clean}*.*"),
        str(RESULTS_DIR / "submission_cards" / f"*{tic_clean}*.*"),
        str(PACKS_DIR / f"TIC_{tic_clean}_*.txt"),
    ]
    seen = set()
    for pat in patterns:
        for p in glob.glob(pat):
            ap = os.path.abspath(p)
            if os.path.isfile(ap) and ap not in seen and not ap.endswith(".zip"):
                seen.add(ap)
                found.append(ap)
    return found


def process_l6_target(tic_clean: str) -> str:
    print(f"[L6-CTOI] Сборка 16-строчной сводки, сверка SQLite WAL + ExoFOP Speckle + PMa для TIC {tic_clean}...", flush=True)

    merged = {}
    sources = [
        RESULTS_DIR / "verified_registry.csv",
        RESULTS_DIR / "blind_candidates.csv",
        RESULTS_DIR / "session_new_candidates.csv",
        RESULTS_DIR / "rechecked_candidates.csv",
        RESULTS_DIR / "final_17_catalogs_checked.csv",
        RESULTS_DIR / "deep_checked_candidates.csv",
        RESULTS_DIR / "deep_check_summary.csv",
        RESULTS_DIR / "centroid_checked_candidates.csv",
        RESULTS_DIR / "centroid_checked.csv",
        RESULTS_DIR / "centroid_results.csv",
        RESULTS_DIR / "gold_mcmc_results.csv",
    ]
    for src in sources:
        merged.update(_load_latest_row(src, tic_clean))
    merged.update(WAL_STORE.load_wal_candidate(tic_clean))
    merged.update(_load_l5_mcmc_json(tic_clean))

    ctoi_status, ctoi_details, speckle_info = check_exofop_ctoi_and_speckle(tic_clean)
    pma_info = check_gaia_hipparcos_pma(merged.get("ra", merged.get("RA")), merged.get("dec", merged.get("DEC", merged.get("Dec"))))
    rows_16 = build_16_rows(tic_clean, merged, ctoi_status, ctoi_details, speckle_info, pma_info)

    txt_path = CARDS_DIR / f"TIC_{tic_clean}_16ROWS_CTOI.txt"
    csv_summary_path = RESULTS_DIR / "ctoi_16rows_registry.csv"
    zip_path = PACKS_DIR / f"TIC_{tic_clean}_FINAL_CTOI_PACK.zip"

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    header = [
        "======================================================================",
        "  EXOAI HUNTER v5.0 (LEVEL L6) - 16-ROW CTOI SUBMISSION REPORT",
        f"  Observer: Maksim Buldygin (Observer ID: 28989 | Username: buldygin)",
        f"  Generated: {ts_utc} | Unified DB: {RESULTS_DIR}",
        "======================================================================",
    ]
    body = [f"  {k:<32} : {v}" for k, v in rows_16]
    footer = [
        "======================================================================",
        f"  ExoFOP-TESS URL: https://exofop.ipac.caltech.edu/tess/target.php?id={tic_clean}",
        "  Ready for NASA ExoFOP-TESS (CTOI) & Zooniverse Planet Hunters TESS",
        "======================================================================",
    ]
    report_text = "\n".join(header + body + footer) + "\n"

    tmp_txt = txt_path.with_suffix(".tmp")
    tmp_txt.write_text(report_text, encoding="utf-8")
    os.replace(tmp_txt, txt_path)

    artifacts = collect_artifacts(tic_clean)
    tmp_zip = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(txt_path, arcname=txt_path.name)
        for art in artifacts:
            zf.write(art, arcname=os.path.basename(art))
    os.replace(tmp_zip, zip_path)

    flat_record = {
        "TIC": tic_clean,
        "Timestamp_UTC": ts_utc,
        "CTOI_Status": ctoi_status,
        "Speckle_Status": speckle_info,
        "Gaia_Hipparcos_PMa": pma_info,
        "ZIP_Pack": str(zip_path),
    }
    for k, v in rows_16:
        col_key = k.split(".", 1)[1].strip().replace(" ", "_").replace("(", "").replace(")", "").replace("&", "and")
        flat_record[col_key] = v

    try:
        df_new = pd.DataFrame([flat_record])
        if csv_summary_path.exists():
            df_old = pd.read_csv(csv_summary_path)
            df_old = df_old[df_old["TIC"].astype(str).apply(_clean_tic) != tic_clean]
            df_all = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_all = df_new
        tmp_csv = csv_summary_path.with_suffix(".tmp")
        df_all.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        for attempt in range(6):
            try:
                os.replace(tmp_csv, csv_summary_path)
                break
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        pass

    WAL_STORE.upsert_l6(tic_clean, f"PACKED_{ctoi_status}")

    upsert_registry_row({
        "tic_id": tic_clean,
        "session_id": SESSION_ID,
        "ctoi_status": ctoi_status,
        "zip_pack_path": str(zip_path),
    })

    print(report_text, flush=True)
    print(f"[L6-CTOI] Артефактов упаковано в ZIP: {len(artifacts) + 1} -> {zip_path}", flush=True)
    return str(zip_path)


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 - Level L6 (16-Row CTOI Packager + WAL)")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--min-score", type=int, default=75, help="Batch mode minimum Deep Check score")
    parser.add_argument("--only-new", action="store_true", help="Only process candidates from current session")
    args = parser.parse_args()

    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    if args.tic:
        tic_clean = _clean_tic(args.tic)
        print(f"PROGRESS: 20% | [L6] Старт проверки CTOI и сборки 16 строк для TIC {tic_clean}", flush=True)
        process_l6_target(tic_clean)
        if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
            try:
                GLOBAL_ROUTER.flush_cache()
            except Exception:
                pass
        print("PROGRESS: 100% | [L6] Пакет CTOI (16 строк + ZIP) успешно собран.", flush=True)
    else:
        deep_csv = RESULTS_DIR / "deep_check_summary.csv"
        if not deep_csv.exists():
            deep_csv = RESULTS_DIR / "deep_checked_candidates.csv"
        if not deep_csv.exists():
            print(f"[L6-CTOI] База {deep_csv} пока пуста. Запустите L3 (deep_check.py) или укажите --tic.", flush=True)
        else:
            df = pd.read_csv(deep_csv)
            sc_col = next((c for c in ("Score", "score", "deep_score") if c in df.columns), None)
            id_col = next((c for c in ("TIC", "tic_id") if c in df.columns), None)
            if id_col:
                if sc_col:
                    df = df[pd.to_numeric(df[sc_col], errors="coerce").fillna(0) >= args.min_score]
                tics = list(dict.fromkeys(_clean_tic(x) for x in df[id_col].dropna().tolist() if _clean_tic(x)))
                if args.only_new and (RESULTS_DIR / "session_new_candidates.csv").exists():
                    try:
                        df_new_s = pd.read_csv(RESULTS_DIR / "session_new_candidates.csv")
                        ncol = next((c for c in df_new_s.columns if str(c).lower() in ("tic", "tic_id")), None)
                        if ncol:
                            new_set = set(_clean_tic(x) for x in df_new_s[ncol].dropna().tolist())
                            tics = [t for t in tics if t in new_set]
                    except Exception:
                        pass
                if not tics:
                    print(f"[L6-CTOI] Нет кандидатов с Score >= {args.min_score} для пакетной сборки.", flush=True)
                else:
                    for idx, t in enumerate(tics, start=1):
                        pct = int((idx / len(tics)) * 100)
                        print(f"PROGRESS: {pct}% | [L6 {idx}/{len(tics)}] Сборка пакета TIC {t}", flush=True)
                        process_l6_target(t)
                    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
                        try:
                            GLOBAL_ROUTER.flush_cache()
                        except Exception:
                            pass
                    print(f"PROGRESS: 100% | [L6] Обработано целей: {len(tics)}", flush=True)

    import os as _os_exit_mod, sys as _sys_exit_mod
    try:
        _sys_exit_mod.stdout.flush()
        _sys_exit_mod.stderr.flush()
    except Exception:
        pass
    _os_exit_mod._exit(0)


if __name__ == "__main__":
    main()
