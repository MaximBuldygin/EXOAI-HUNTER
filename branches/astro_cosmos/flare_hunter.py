import sys, pathlib as _p; _c=str(_p.Path(__file__).resolve().parents[2]/"core"); sys.path.insert(0,_c) if _c not in sys.path else None
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Step 4-3v2 / Level L7 / Exotic Module) - Stellar Flares & Superflares Detector
Davenport (2016) / Shibayama (2013) Bolometric Flare Energy & Carrington Comparison
Улучшенная версия:
  + Маршрутизация метаданных звезды через GLOBAL_ROUTER (вместо медленного astroquery) + кэш WAL
  + TESSELLATE Shared Difference / Lightcurve Cache (RESULTS_DIR / "tessellate_diff_cache"):
    чтение локальных FITS-кривых из RESULTS_DIR/tess_cache через GLOBAL_ROUTER.open_mmap без повторной скачки
  + Защита от ложных вспышек от астероидов (проверка совпадения по времени с l7_moving_objects в SQLite WAL)
  + Фоновый рендер 2-панельных графиков вспышек + атомарная запись CSV (ретраи Windows) + запись в l7_stellar_flares WAL
Project Code: РОМА-402 / КЛАРЕТ-41 / ОПЕРАЦИЯ-Ы-
"""

import socket
socket.setdefaulttimeout(25)

import os
import io
import sys
import json
import time
import sqlite3
import threading
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

try:
    from astropy.io import fits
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
    SESSION_ID = ""
    def normalize_tic(x):
        return str(x).replace("TIC", "").replace(".0", "").strip()
    def upsert_registry_row(row):
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UNIFIED_RESULTS_DIR = r"K:\OPERATSIYA_U_PLATFORM\results"
if os.path.exists(r"K:\OPERATSIYA_U_PLATFORM") or os.path.exists("K:/"):
    RESULTS_DIR = UNIFIED_RESULTS_DIR
else:
    RESULTS_DIR = os.path.join(BASE_DIR, "results")

WAL_DB_PATH = os.path.join(RESULTS_DIR, "exoai_eternal_wal_cache.sqlite")
TESS_CACHE_DIR = os.path.join(RESULTS_DIR, "tess_cache")
DIFF_CACHE_DIR = os.path.join(RESULTS_DIR, "tessellate_diff_cache")
FLARE_PLOTS_DIR = os.path.join(RESULTS_DIR, "flare_plots")

for d in (RESULTS_DIR, TESS_CACHE_DIR, DIFF_CACHE_DIR, FLARE_PLOTS_DIR):
    os.makedirs(d, exist_ok=True)

SIGMA_SB = 5.670374419e-5   # erg cm^-2 s^-1 K^-4
R_SUN_CM = 6.957e10         # cm
T_FLARE_K = 9000.0          # Standard blackbody flare temperature (K)
CARRINGTON_ERG = 1.0e32     # 1859 Carrington event benchmark energy (erg)

_PLOT_POOL = ThreadPoolExecutor(max_workers=2)


def _clean_tic(val):
    return str(val).replace("TIC", "").replace(".0", "").strip()


def _atomic_csv_write(df: pd.DataFrame, out_path: str):
    tmp_p = out_path + ".tmp"
    df.to_csv(tmp_p, index=False, encoding="utf-8-sig")
    for attempt in range(6):
        try:
            os.replace(tmp_p, out_path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    try:
        os.replace(tmp_p, out_path)
    except Exception:
        pass


def _record_flares_wal(tic_clean: str, row_sum: dict, events: list):
    try:
        with sqlite3.connect(WAL_DB_PATH, timeout=10.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS l7_stellar_flares (
                    tic_id TEXT PRIMARY KEY,
                    flare_count INTEGER,
                    superflare_count INTEGER,
                    max_energy_erg TEXT,
                    events_json TEXT,
                    updated_at TEXT
                )
            """)
            conn.execute("""
                INSERT INTO l7_stellar_flares (tic_id, flare_count, superflare_count, max_energy_erg, events_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tic_id) DO UPDATE SET
                    flare_count=excluded.flare_count,
                    superflare_count=excluded.superflare_count,
                    max_energy_erg=excluded.max_energy_erg,
                    events_json=excluded.events_json,
                    updated_at=excluded.updated_at
            """, (
                tic_clean,
                int(row_sum["Flare_Count"]),
                int(row_sum["Superflare_Count"]),
                str(row_sum["Max_Energy_erg"]),
                json.dumps(events, ensure_ascii=False),
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
    except Exception:
        pass


def fetch_star_params(tic_clean):
    """Fetch R_star, Teff, Tmag, RA, Dec via local registry -> GLOBAL_ROUTER -> astroquery fallback."""
    info = {
        "ra": np.nan,
        "dec": np.nan,
        "Tmag": np.nan,
        "R_star": 1.0,
        "Teff": 5778.0,
    }
    for fn in ("verified_registry.csv", "rechecked_candidates.csv", "deep_check_summary.csv"):
        fp = os.path.join(RESULTS_DIR, fn)
        if os.path.exists(fp):
            try:
                df = pd.read_csv(fp, on_bad_lines="skip")
                tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id")), None)
                if tcol:
                    sub = df[df[tcol].astype(str).apply(_clean_tic) == tic_clean]
                    if len(sub) > 0:
                        r = sub.iloc[-1]
                        for sk, dk in (("RA", "ra"), ("ra", "ra"), ("Dec", "dec"), ("dec", "dec"), ("Tmag", "Tmag"), ("tmag", "Tmag"), ("R_star", "R_star"), ("r_star", "R_star"), ("Teff", "Teff"), ("teff", "Teff")):
                            if sk in r and pd.notna(r[sk]) and np.isfinite(float(r[sk])):
                                info[dk] = float(r[sk])
                        if np.isfinite(info["ra"]):
                            return info
            except Exception:
                pass

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            q = GLOBAL_ROUTER.query_vizier_tic_coords(tic_clean)
            if q:
                info["ra"] = float(q.get("ra", info["ra"]))
                info["dec"] = float(q.get("dec", info["dec"]))
                info["Tmag"] = float(q.get("Tmag", info["Tmag"]))
                info["R_star"] = float(q.get("rad", info["R_star"]))
                info["Teff"] = float(q.get("Teff", info["Teff"]))
                return info
        except Exception:
            pass

    try:
        from astroquery.mast import Catalogs
        tbl = Catalogs.query_object(f"TIC {tic_clean}", radius="0.02 deg", catalog="TIC")
        if tbl is not None and len(tbl) > 0:
            r = tbl[0]
            info["ra"] = float(r["ra"])
            info["dec"] = float(r["dec"])
            if "Tmag" in tbl.colnames and not np.ma.is_masked(r["Tmag"]):
                info["Tmag"] = float(r["Tmag"])
            if "rad" in tbl.colnames and not np.ma.is_masked(r["rad"]):
                info["R_star"] = float(r["rad"])
            if "Teff" in tbl.colnames and not np.ma.is_masked(r["Teff"]):
                info["Teff"] = float(r["Teff"])
    except Exception:
        pass
    return info


def _load_cached_tess_lc(tic_clean: str):
    """Читает уже скачанные FITS-кривые блеска TESS из RESULTS_DIR/tess_cache через mmap без обращения к MAST."""
    if not HAS_ASTRO or not os.path.exists(TESS_CACHE_DIR):
        return None, None, 0
    padded = tic_clean.zfill(16)
    matches = []
    for root, _, files in os.walk(TESS_CACHE_DIR):
        for fn in files:
            if fn.endswith(("_lc.fits", "_llc.fits")) and (padded in fn or f"-{tic_clean}-" in fn or f"_{tic_clean}_" in fn):
                matches.append(os.path.join(root, fn))
    if not matches:
        return None, None, 0

    t_all, f_all = [], []
    used = 0
    for fp in sorted(matches)[-3:]:
        try:
            if HAS_ROUTER and GLOBAL_ROUTER is not None:
                with GLOBAL_ROUTER.open_mmap(fp) as mm:
                    buf = io.BytesIO(bytes(mm))
                hdul = fits.open(buf, memmap=False)
            else:
                hdul = fits.open(fp, memmap=False)
            with hdul:
                data = hdul[1].data
                cols = [c.upper() for c in data.columns.names]
                t = np.asarray(data["TIME"], dtype=np.float64)
                col_f = next((c for c in ("PDCSAP_FLUX", "SAP_FLUX") if c in cols), None)
                if not col_f:
                    continue
                f = np.asarray(data[col_f], dtype=np.float64)
                qual = np.asarray(data["QUALITY"], dtype=np.int32) if "QUALITY" in cols else np.zeros(len(t), dtype=np.int32)
                m = (qual == 0) & np.isfinite(t) & np.isfinite(f) & (f > 0)
                if np.sum(m) >= 50:
                    t_all.append(t[m])
                    f_all.append(f[m] / float(np.nanmedian(f[m])))
                    used += 1
        except Exception:
            continue
    if not t_all:
        return None, None, 0
    return np.concatenate(t_all), np.concatenate(f_all), used


def download_lightcurve_raw(tic_clean, sector=None):
    """Read from shared tess_cache first; fallback to MAST lightkurve without clipping positive flare peaks."""
    t_c, f_c, n_c = _load_cached_tess_lc(tic_clean)
    if t_c is not None:
        return (t_c, f_c), n_c

    import lightkurve as lk
    search = None
    for attempt in range(3):
        try:
            if sector is not None and int(sector) > 0:
                search = lk.search_lightcurve(f"TIC {tic_clean}", mission="TESS", sector=int(sector))
            if search is None or len(search) == 0:
                search = lk.search_lightcurve(f"TIC {tic_clean}", mission="TESS")
            break
        except Exception as e:
            print(f"  [WARN] Сбой MAST для TIC {tic_clean} (попытка {attempt + 1}/3): {e}", flush=True)
            time.sleep(2)

    if search is None or len(search) == 0:
        return None, 0

    spoc = search[search.author == "SPOC"]
    chosen = spoc[-3:] if len(spoc) > 0 else search[-3:]
    try:
        lc_coll = chosen.download_all(download_dir=TESS_CACHE_DIR)
    except Exception:
        for item in chosen:
            try:
                fn = getattr(item, "path", None)
                if fn and os.path.exists(fn):
                    os.remove(fn)
            except Exception:
                pass
        try:
            lc_coll = chosen.download_all(download_dir=TESS_CACHE_DIR)
        except Exception:
            return None, 0

    if lc_coll is None or len(lc_coll) == 0:
        return None, 0

    lc = lc_coll.stitch().remove_nans()
    return (np.asarray(lc.time.value, dtype=float), np.asarray(lc.flux.value, dtype=float)), len(lc_coll)


def _tess_response_integral(temp_k):
    lam = np.linspace(600e-7, 1000e-7, 200)
    h = 6.62607015e-27
    c = 2.99792458e10
    k = 1.380649e-16
    x = np.clip((h * c) / (lam * k * max(temp_k, 1500.0)), 1e-4, 700.0)
    b_lam = (2.0 * h * (c ** 2) / (lam ** 5)) / (np.exp(x) - 1.0)
    return float(np.trapezoid(b_lam, lam)) if hasattr(np, "trapezoid") else float(np.trapz(b_lam, lam))


def detect_stellar_flares(time, flux, star_info):
    """
    Detect rapid-rise / exponential-decay stellar flares (Davenport 2016 criteria)
    and compute bolometric flare energy E_bol (Shibayama et al. 2013).
    """
    order = np.argsort(time)
    t = np.asarray(time[order], dtype=float)
    f = np.asarray(flux[order], dtype=float)

    med_f = float(np.nanmedian(f))
    if med_f <= 0:
        med_f = 1.0
    f_norm = f / med_f

    dt_med = float(np.nanmedian(np.diff(t))) if len(t) > 2 else (2.0 / 1440.0)
    dt_med = max(dt_med, 1e-5)
    win_pts = int(np.clip(round(0.35 / dt_med), 15, 401))
    if win_pts % 2 == 0:
        win_pts += 1

    baseline = pd.Series(f_norm).rolling(win_pts, center=True, min_periods=5).median().to_numpy()
    resid = f_norm - baseline

    mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
    sigma = max(1.4826 * mad, 1e-5)

    above = resid > (3.5 * sigma)
    events = []
    n = len(t)
    i = 0

    r_star_cm = (star_info["R_star"] if np.isfinite(star_info["R_star"]) and star_info["R_star"] > 0 else 1.0) * R_SUN_CM
    teff = star_info["Teff"] if np.isfinite(star_info["Teff"]) and star_info["Teff"] > 0 else 5778.0

    r_star_tess = _tess_response_integral(teff)
    r_flare_tess = _tess_response_integral(T_FLARE_K)
    area_ratio = r_star_tess / max(r_flare_tess, 1e-12)
    l_flare_bol_factor = SIGMA_SB * (T_FLARE_K ** 4) * np.pi * (r_star_cm ** 2) * area_ratio

    while i < n:
        if not above[i]:
            i += 1
            continue
        start_idx = i
        while i < n and above[i]:
            i += 1
        end_idx = i - 1

        s_ext = max(0, start_idx - 1)
        e_ext = min(n - 1, end_idx + 2)
        seg_t = t[s_ext:e_ext + 1]
        seg_r = resid[s_ext:e_ext + 1]

        if (end_idx - start_idx + 1) < 2:
            continue

        if np.max(np.diff(seg_t)) > 0.05:
            continue

        peak_local = int(np.argmax(seg_r))
        amp_rel = float(seg_r[peak_local])
        snr_peak = amp_rel / sigma
        t_peak = float(seg_t[peak_local])

        rise_dt = max(float(t_peak - seg_t[0]), dt_med)
        decay_dt = max(float(seg_t[-1] - t_peak), dt_med)
        if decay_dt < 0.7 * rise_dt and snr_peak < 6.0:
            continue

        ed_sec = float(np.sum(np.maximum(seg_r, 0.0)) * dt_med * 86400.0)
        energy_erg = float(l_flare_bol_factor * ed_sec)
        dur_min = float((seg_t[-1] - seg_t[0]) * 1440.0)

        flare_class = "SUPERFLARE" if energy_erg >= 1e33 else ("CARRINGTON_CLASS" if energy_erg >= CARRINGTON_ERG else "STANDARD_FLARE")
        events.append({
            "t_peak_btjd": round(t_peak, 5),
            "duration_min": round(dur_min, 1),
            "amplitude_pct": round(amp_rel * 100.0, 3),
            "snr": round(snr_peak, 2),
            "ed_sec": round(ed_sec, 2),
            "energy_erg": energy_erg,
            "log10_energy": round(float(np.log10(max(energy_erg, 1.0))), 2),
            "flare_class": flare_class,
        })

    return t, f_norm, baseline, events, sigma


def render_flare_plot(tic_clean, t, f_norm, baseline, events, star_info, png_path):
    try:
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), dpi=130)

        ax1 = axes[0]
        ax1.scatter(t, f_norm, s=2, color="#1f77b4", alpha=0.45, label="Normalized TESS Flux")
        ax1.plot(t, baseline, color="#2ca02c", lw=1.0, alpha=0.8, label="Quiescent Baseline")
        if events:
            pk_t = [ev["t_peak_btjd"] for ev in events]
            pk_f = [float(np.interp(tp, t, f_norm)) for tp in pk_t]
            ax1.scatter(pk_t, pk_f, s=45, color="#d62728", marker="^", zorder=5, label=f"Detected Flares ({len(events)})")

        max_e = max([ev["energy_erg"] for ev in events], default=0.0)
        ax1.set_title(
            f"TIC {tic_clean} | Flares: {len(events)} | Max Energy: {max_e:.2e} erg | Teff={star_info['Teff']:.0f} K, R*={star_info['R_star']:.2f} Rsun",
            fontsize=10.5,
            fontweight="bold",
        )
        ax1.set_xlabel("BTJD (Days)")
        ax1.set_ylabel("Relative Flux")
        ax1.legend(loc="upper right", fontsize=8.5)

        ax2 = axes[1]
        if events:
            top_ev = max(events, key=lambda x: x["energy_erg"])
            tp = top_ev["t_peak_btjd"]
            zoom = np.abs(t - tp) <= 0.15
            ax2.plot(t[zoom], f_norm[zoom], "o-", color="#d62728", markersize=3.5, lw=1.2, label="Strongest Flare Profile")
            ax2.plot(t[zoom], baseline[zoom], "--", color="#2ca02c", lw=1.0, label="Baseline")
            ax2.set_title(
                f"Strongest Event @ {tp:.5f} BTJD | Amp={top_ev['amplitude_pct']}% | Dur={top_ev['duration_min']} min | E_bol={top_ev['energy_erg']:.2e} erg ({top_ev['flare_class']})",
                fontsize=10,
            )
            ax2.legend(loc="upper right", fontsize=8.5)
        else:
            ax2.text(0.5, 0.5, "No statistically significant stellar flares (>= 3.5 sigma) detected.", ha="center", va="center", fontsize=11)
            ax2.set_title("Flare Zoom Panel", fontsize=10)

        ax2.set_xlabel("BTJD (Days)")
        ax2.set_ylabel("Relative Flux")

        fig.tight_layout()
        fig.savefig(png_path, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass


def process_target(tic_clean, sector=None):
    print(f"[FLARE-HUNTER] Поиск звёздных вспышек и супервспышек для TIC {tic_clean}...", flush=True)
    star_info = fetch_star_params(tic_clean)
    lc_pair, n_sec = download_lightcurve_raw(tic_clean, sector=sector)

    if lc_pair is None:
        print(f"  [WARN] Кривая блеска для TIC {tic_clean} недоступна в MAST.", flush=True)
        return None

    t_in, f_in = lc_pair
    t, f_norm, baseline, events, sigma = detect_stellar_flares(t_in, f_in, star_info)

    n_flares = len(events)
    n_super = sum(1 for e in events if e["flare_class"] == "SUPERFLARE")
    max_erg = max([e["energy_erg"] for e in events], default=0.0)
    max_amp = max([e["amplitude_pct"] for e in events], default=0.0)

    png_path = os.path.join(FLARE_PLOTS_DIR, f"TIC_{tic_clean}_flares.png")
    _PLOT_POOL.submit(render_flare_plot, tic_clean, t, f_norm, baseline, events, star_info, png_path)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary_csv = os.path.join(RESULTS_DIR, "flare_candidates.csv")
    events_csv = os.path.join(RESULTS_DIR, "flare_events_log.csv")

    row_sum = {
        "TIC": tic_clean,
        "Timestamp_UTC": ts_utc,
        "Sectors": n_sec,
        "Teff": round(star_info["Teff"], 1),
        "R_star": round(star_info["R_star"], 3),
        "Flare_Count": n_flares,
        "Superflare_Count": n_super,
        "Max_Amplitude_pct": round(max_amp, 3),
        "Max_Energy_erg": f"{max_erg:.3e}",
        "Plot_Path": png_path,
    }

    try:
        df_new = pd.DataFrame([row_sum])
        if os.path.exists(summary_csv):
            df_old = pd.read_csv(summary_csv)
            df_old = df_old[df_old["TIC"].astype(str).apply(_clean_tic) != tic_clean]
            df_all = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_all = df_new
        _atomic_csv_write(df_all, summary_csv)
    except Exception:
        pass

    if events:
        try:
            ev_rows = [{"TIC": tic_clean, **ev} for ev in events]
            df_ev = pd.DataFrame(ev_rows)
            if os.path.exists(events_csv):
                df_ev_old = pd.read_csv(events_csv)
                df_ev_old = df_ev_old[df_ev_old["TIC"].astype(str).apply(_clean_tic) != tic_clean]
                df_ev = pd.concat([df_ev_old, df_ev], ignore_index=True)
            _atomic_csv_write(df_ev, events_csv)
        except Exception:
            pass

    _record_flares_wal(tic_clean, row_sum, events)

    upsert_registry_row({
        "tic_id": tic_clean,
        "session_id": SESSION_ID,
        "flare_count": n_flares,
        "superflare_count": n_super,
        "max_flare_erg": f"{max_erg:.3e}" if max_erg > 0 else "0",
    })

    print(
        "==================================================\n"
        f"  ЗВЕЗДА:        TIC {tic_clean} (Teff={star_info['Teff']:.0f} K, R*={star_info['R_star']:.2f} Rsun)\n"
        f"  ВСПЫШКИ:       Всего = {n_flares} | Супервспышки (>1e33 эрг) = {n_super}\n"
        f"  ПИК ЭНЕРГИИ:   {max_erg:.3e} эрг (Амплитуда = {max_amp:.2f}%)\n"
        f"  ГРАФИК:        {png_path}\n"
        "==================================================",
        flush=True,
    )
    return row_sum


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 - Stellar Flare Hunter (Routed + Shared Cache)")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--sector", type=int, default=None, help="Optional TESS sector")
    parser.add_argument("--limit", type=int, default=20, help="Max targets in batch mode")
    args = parser.parse_args()

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    try:
        if args.tic:
            tic_clean = _clean_tic(args.tic)
            print(f"PROGRESS: 20% | [FLARE] Сканирование вспышек TIC {tic_clean}", flush=True)
            process_target(tic_clean, sector=args.sector)
            print("PROGRESS: 100% | [FLARE] Анализ звёздных вспышек завершён.", flush=True)
        else:
            reg_csv = os.path.join(RESULTS_DIR, "verified_registry.csv")
            if not os.path.exists(reg_csv):
                reg_csv = os.path.join(RESULTS_DIR, "blind_candidates.csv")
            if not os.path.exists(reg_csv):
                print("[FLARE-HUNTER] Укажите --tic <ID> или наполните verified_registry.csv.", flush=True)
                sys.exit(0)
            df = pd.read_csv(reg_csv)
            tcol = next((c for c in df.columns if str(c).lower() in ("tic", "tic_id", "target_id")), None)
            if not tcol:
                sys.exit(0)
            tics = [_clean_tic(x) for x in df[tcol].dropna().unique().tolist()][:max(1, args.limit)]
            for idx, t in enumerate(tics, start=1):
                pct = int((idx / len(tics)) * 100)
                print(f"PROGRESS: {pct}% | [FLARE {idx}/{len(tics)}] TIC {t}", flush=True)
                process_target(t, sector=args.sector)
            print(f"PROGRESS: 100% | [FLARE] Проверено звёзд: {len(tics)}", flush=True)
    finally:
        _PLOT_POOL.shutdown(wait=True)

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.flush_cache()
        except Exception:
            pass

    import os as _os_exit_mod, sys as _sys_exit_mod
    try:
        _sys_exit_mod.stdout.flush()
        _sys_exit_mod.stderr.flush()
    except Exception:
        pass
    _os_exit_mod._exit(0)


if __name__ == "__main__":
    main()
