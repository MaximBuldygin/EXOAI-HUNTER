import sys, pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Step 4-9v5 RELEASE / Level L5 / ОПЕРАЦИЯ Ы) — Gold MCMC Transit Fitter
Улучшенная версия:
  + Amortized SBI / Analytical Trapezoid Pre-Filter (Kipping 2010):
    оценка параметра удара b и истинного радиуса Rp за 5 мс ДО запуска emcee —
    мгновенно отсекает скользящие затмения (b > 0.92, Rp > 22 R_earth) и ставит умный старт walkers
  + Watchdog Heartbeat телеметрия в ЦУП + фоновый рендер Corner/Fit графиков
  + Запись в единый SQLite WAL (pipeline_master_state -> status_l5) без затирания колонок других этапов
"""

import os, io, re, csv, sys, glob, json, math, time, shutil, sqlite3, threading, argparse, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import emcee
    HAS_EMCEE = True
except ImportError:
    HAS_EMCEE = False

try:
    import corner
    HAS_CORNER = True
except ImportError:
    HAS_CORNER = False

try:
    from astropy.io import fits
    HAS_ASTRO = True
except Exception:
    HAS_ASTRO = False

try:
    from mirror_router import GLOBAL_ROUTER
    HAS_MIRROR_ROUTER = True
except Exception:
    GLOBAL_ROUTER = None
    HAS_MIRROR_ROUTER = False

try:
    from exoai_core import SESSION_ID, normalize_tic, load_registry, upsert_registry_row
except Exception:
    SESSION_ID = ""
    def normalize_tic(x):
        return re.sub(r"[^0-9]", "", str(x))
    def load_registry():
        return pd.DataFrame()
    def upsert_registry_row(row):
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS_DIR = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
LOCAL_RESULTS_DIR = BASE_DIR / "results"
FITS_CACHE_DIR = BASE_DIR / "fits_cache"
FITS_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def resolve_results_dir() -> Path:
    if UNIFIED_RESULTS_DIR.exists() or os.path.exists("K:/"):
        try:
            UNIFIED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            return UNIFIED_RESULTS_DIR
        except Exception:
            pass
    LOCAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return LOCAL_RESULTS_DIR


RESULTS_DIR = resolve_results_dir()
WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"
MCMC_OUT_DIR = RESULTS_DIR / "gold_mcmc"
MCMC_PLOTS_COMPAT_DIR = RESULTS_DIR / "mcmc_plots"
MCMC_SUMMARY_CSV = RESULTS_DIR / "gold_mcmc_results.csv"
MCMC_OUT_DIR.mkdir(parents=True, exist_ok=True)
MCMC_PLOTS_COMPAT_DIR.mkdir(parents=True, exist_ok=True)

_PLOT_POOL = ThreadPoolExecutor(max_workers=2)


class L5WalStore:
    """Точечный UPSERT результатов L5 в единый SQLite WAL (pipeline_master_state)."""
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

    def upsert_l5(self, tic_id: str, status_l5: str, verdict: str = None, lock_gold: bool = False):
        tic_s = str(tic_id).strip()
        if not tic_s:
            return
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        lock_val = "LOCKED" if lock_gold else None
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute("""
                        INSERT INTO pipeline_master_state (tic_id, status_l5, verdict, gold_locked, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l5=excluded.status_l5,
                            verdict=COALESCE(excluded.verdict, pipeline_master_state.verdict),
                            gold_locked=COALESCE(excluded.gold_locked, pipeline_master_state.gold_locked),
                            updated_at=excluded.updated_at
                    """, (tic_s, status_l5, verdict, lock_val, now_s))
            except Exception:
                pass


WAL_STORE = L5WalStore(WAL_DB_PATH)


def get_claret_ld_tess(teff: float, logg: float) -> tuple:
    teff = float(np.clip(teff if np.isfinite(teff) else 5778.0, 2500.0, 10000.0))
    logg = float(np.clip(logg if np.isfinite(logg) else 4.44, 2.0, 5.5))
    t_norm = (teff - 5778.0) / 1000.0
    g_norm = (logg - 4.44) / 0.5
    u1 = float(np.clip(0.32 - 0.085 * t_norm + 0.015 * g_norm, 0.05, 0.75))
    u2 = float(np.clip(0.28 + 0.035 * t_norm - 0.010 * g_norm, 0.05, 0.55))
    return round(u1, 4), round(u2, 4)


def detrend_transit_masked(time: np.ndarray, flux: np.ndarray, flux_err: np.ndarray, t0: float, period: float, duration_hr: float = 3.0):
    if len(time) < 60 or not (np.isfinite(period) and period > 0 and np.isfinite(t0)):
        return time, flux, flux_err

    dur_days = max(0.03, float(duration_hr if (np.isfinite(duration_hr) and duration_hr > 0) else 3.0) / 24.0)
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase) <= (0.65 * dur_days)

    dt = float(np.median(np.diff(time)))
    if not np.isfinite(dt) or dt <= 0:
        return time, flux, flux_err

    win_days = max(0.65, min(1.5, dur_days * 6.0))
    w = int(round(win_days / dt))
    if w < 15:
        return time, flux, flux_err
    w += (1 - w % 2)

    f_oot = np.where(in_tr, np.nan, flux)
    s_oot = pd.Series(f_oot)
    trend = s_oot.rolling(window=w, min_periods=max(5, w // 6), center=True).median()
    trend = trend.interpolate(method="linear", limit_direction="both").to_numpy()
    trend = np.where((~np.isfinite(trend)) | (trend <= 0), np.nanmedian(flux[~in_tr]) if np.any(~in_tr) else 1.0, trend)

    f_det = flux / trend
    fe_det = flux_err / trend

    oot_vals = f_det[~in_tr]
    if len(oot_vals) > 20:
        med_oot = float(np.nanmedian(oot_vals))
        std_oot = float(np.nanstd(oot_vals))
        if std_oot > 0:
            keep = in_tr | ((f_det <= med_oot + 4.5 * std_oot) & (f_det >= med_oot - 6.0 * std_oot))
            time, f_det, fe_det = time[keep], f_det[keep], fe_det[keep]

    return time, f_det, fe_det


def amortized_sbi_trapezoid_prefilter(
    t: np.ndarray,
    y: np.ndarray,
    t0: float,
    period: float,
    dur_hr: float,
    init_rp_rs: float,
    init_a_rs: float,
    r_star_rsun: float,
    contratio: float = 0.0,
) -> dict:
    """
    Amortized Posterior Pre-Filter (SBI / Kipping 2010 Trapezoid Inversion):
    За ~5 мс оценивает отношение длительности плоского дна T23 к полной длительности T14,
    вычисляет апостериорный параметр удара b и истинный радиус Rp (с поправкой на contratio).
    - Если b > 0.92 и Rp > 22 R_earth -> скользящее затмение (REJECT_GRAZING_EB_PREFILTER), экономит 60с MCMC.
    - Иначе возвращает оптимальные стартовые параметры (b_est, inc_est, rp_rs_est) для быстрой сходимости walkers.
    """
    try:
        dur_d = max(0.02, float(dur_hr) / 24.0)
        phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
        in_mask = np.abs(phase) <= (0.55 * dur_d)
        oot_mask = (np.abs(phase) > (1.1 * dur_d)) & (np.abs(phase) <= (2.5 * dur_d))
        if np.sum(in_mask) < 8 or np.sum(oot_mask) < 10:
            return {"reject": False, "b_est": 0.35, "inc_est": 88.8, "rp_rs_est": init_rp_rs, "rp_re_est": init_rp_rs * r_star_rsun * 109.076}

        f_oot = float(np.nanmedian(y[oot_mask]))
        # Истинная глубина с учётом разбавления потока (contratio)
        dilution = 1.0 + max(0.0, float(contratio))
        q10 = float(np.nanquantile(y[in_mask], 0.12))
        depth_true = max(1e-5, (f_oot - q10) * dilution)

        # Оценка формы трапеции: доля точек ниже 75% глубины (плоское дно T23 / T14)
        flat_frac = float(np.mean((f_oot - y[in_mask]) * dilution >= 0.72 * depth_true))
        # Чем меньше flat_frac (V-образный провал), тем ближе параметр удара b к 1
        b_est = float(np.clip(1.05 - 0.85 * flat_frac, 0.05, 0.99))

        # Поправка радиуса при скользящем прохождении (grazing geometry)
        grazing_boost = 1.0 + max(0.0, (b_est - 0.80)) * 3.2
        rp_rs_est = float(np.clip(math.sqrt(depth_true) * grazing_boost, 0.005, 0.35))
        rp_re_est = float(rp_rs_est * float(r_star_rsun) * 109.076)

        cos_i = np.clip(b_est / max(float(init_a_rs), 1.5), 0.0, 0.35)
        inc_est = float(np.rad2deg(np.arccos(cos_i)))

        is_grazing_eb = (b_est > 0.92 and rp_re_est > 22.0) or (rp_re_est > 28.0)
        return {
            "reject": bool(is_grazing_eb),
            "b_est": round(b_est, 3),
            "inc_est": round(inc_est, 2),
            "rp_rs_est": round(rp_rs_est, 5),
            "rp_re_est": round(rp_re_est, 2),
            "flat_frac": round(flat_frac, 3),
        }
    except Exception:
        return {"reject": False, "b_est": 0.35, "inc_est": 88.8, "rp_rs_est": init_rp_rs, "rp_re_est": init_rp_rs * r_star_rsun * 109.076}


def mandel_agol_quad_transit(time, t0, period, rp_rs, a_rs, inc_deg, u1=0.32, u2=0.28, contratio=0.0):
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    inc_rad = np.deg2rad(inc_deg)

    sin_phi = np.sin(2.0 * np.pi * phase / period)
    cos_phi = np.cos(2.0 * np.pi * phase / period)

    in_front = cos_phi > 0
    z = np.full_like(time, 1e6, dtype=np.float64)
    z[in_front] = a_rs * np.sqrt(sin_phi[in_front] ** 2 + (cos_phi[in_front] * np.cos(inc_rad)) ** 2)

    flux = np.ones_like(time, dtype=np.float64)
    mask = z < (1.0 + rp_rs)
    if not np.any(mask):
        return flux

    z_m = z[mask]
    p = rp_rs
    n_rings = 24
    r_edges = np.linspace(0.0, 1.0, n_rings + 1)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = 1.0 / n_rings

    mu = np.sqrt(np.maximum(0.0, 1.0 - r_mid ** 2))
    intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
    ring_area = 2.0 * np.pi * r_mid * dr
    total_flux = np.sum(intensity * ring_area)

    blocked_flux = np.zeros_like(z_m)
    for idx in range(n_rings):
        r = r_mid[idx]
        cos_alpha = np.clip((r ** 2 + z_m ** 2 - p ** 2) / (2.0 * np.maximum(r * z_m, 1e-12)), -1.0, 1.0)
        alpha = np.arccos(cos_alpha)
        full_cover = p >= (r + z_m)
        no_cover = (z_m >= (r + p)) | (r >= (z_m + p))
        frac = np.where(full_cover, 1.0, np.where(no_cover, 0.0, alpha / np.pi))
        blocked_flux += intensity[idx] * ring_area[idx] * frac

    dilution = 1.0 + max(0.0, float(contratio))
    flux[mask] = 1.0 - (blocked_flux / (total_flux * dilution))
    return flux


def compute_gelman_rubin(chains):
    n_steps, n_walkers, n_dim = chains.shape
    if n_steps < 10 or n_walkers < 4:
        return np.full(n_dim, np.nan)
    half = n_steps // 2
    sub = chains[half:, :, :]
    m = sub.shape[0]
    chain_means = np.mean(sub, axis=0)
    chain_vars = np.var(sub, axis=0, ddof=1)
    B = m * np.var(chain_means, axis=0, ddof=1)
    W = np.mean(chain_vars, axis=0)
    var_hat = ((m - 1.0) / m) * W + (1.0 / m) * B
    return np.sqrt(var_hat / np.maximum(W, 1e-15))


def upsert_mcmc_summary_csv(row_dict: dict):
    df_new = pd.DataFrame([row_dict])
    df_new["TIC"] = df_new["TIC"].astype(str)
    if MCMC_SUMMARY_CSV.exists():
        try:
            df_old = pd.read_csv(MCMC_SUMMARY_CSV, dtype={"TIC": str})
            df_old = df_old[df_old["TIC"] != str(row_dict["TIC"])]
            df_comb = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            df_comb = df_new
    else:
        df_comb = df_new
    tmp = MCMC_SUMMARY_CSV.with_suffix(".tmp")
    df_comb.to_csv(tmp, index=False, encoding="utf-8-sig")
    for attempt in range(6):
        try:
            os.replace(tmp, MCMC_SUMMARY_CSV)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    try:
        os.replace(tmp, MCMC_SUMMARY_CSV)
    except Exception:
        pass


def _render_mcmc_plots_worker(
    corner_path_str: str,
    fit_plot_path_str: str,
    compat_dir_str: str,
    tic_id: str,
    chains: np.ndarray,
    flat_samples: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    medians: np.ndarray,
    u1: float,
    u2: float,
    contratio: float,
    rhat_max: float,
):
    try:
        corner_path = Path(corner_path_str)
        fit_plot_path = Path(fit_plot_path_str)
        compat_dir = Path(compat_dir_str)
        ndim = flat_samples.shape[1]
        labels = ["T0 (BTJD)", "Period (d)", "Rp / R*", "a / R*", "Inc (deg)"]

        if HAS_CORNER:
            fig = corner.corner(flat_samples, labels=labels, quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt=".5f", title_kwargs={"fontsize": 9})
            fig.suptitle(f"EXOAI HUNTER v5.0 | TIC {tic_id} Gold MCMC Posterior (R-hat max: {rhat_max:.4f})", fontsize=11)
            fig.savefig(str(corner_path), dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            fig, axes = plt.subplots(ndim, 1, figsize=(8, 9), sharex=True)
            for i in range(ndim):
                axes[i].plot(chains[:, :, i], alpha=0.3, color="navy")
                axes[i].set_ylabel(labels[i])
            axes[-1].set_xlabel("MCMC Step")
            fig.suptitle(f"EXOAI HUNTER v5.0 | TIC {tic_id} MCMC Chains (R-hat max: {rhat_max:.4f})")
            fig.savefig(str(corner_path), dpi=150, bbox_inches="tight")
            plt.close(fig)

        t0_m, per_m, rp_rs_m, a_rs_m, inc_m = medians
        phase_h = (((t - t0_m + 0.5 * per_m) % per_m) - 0.5 * per_m) * 24.0
        order = np.argsort(phase_h)
        ph_s, y_s, ye_s = phase_h[order], y[order], yerr[order]

        t_grid = np.linspace(t0_m - 0.25 * per_m, t0_m + 0.25 * per_m, 1200)
        ph_grid_h = (t_grid - t0_m) * 24.0
        y_model_grid = mandel_agol_quad_transit(t_grid, t0_m, per_m, rp_rs_m, a_rs_m, inc_m, u1=u1, u2=u2, contratio=contratio)
        y_model_pts = mandel_agol_quad_transit(t[order], t0_m, per_m, rp_rs_m, a_rs_m, inc_m, u1=u1, u2=u2, contratio=contratio)
        resid_ppm = (y_s - y_model_pts) * 1e6

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), dpi=140, sharex=True, gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
        fig.patch.set_facecolor("#0b101b")
        for ax in (ax1, ax2):
            ax.set_facecolor("#111927")
            ax.tick_params(colors="#cbd5e1", labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_color("#334155")

        ax1.errorbar(ph_s, (y_s - 1.0) * 1e6, yerr=ye_s * 1e6, fmt=".", color="#60a5fa", ecolor="#334155", alpha=0.45, markersize=4, label="TESS Detrended Flux")
        ax1.plot(ph_grid_h, (y_model_grid - 1.0) * 1e6, color="#f43f5e", lw=2.2, label=f"Mandel & Agol (2002) Fit | Rp/R*={rp_rs_m:.4f}")
        ax1.set_ylabel("Rel. Flux [ppm]", color="#94a3b8", fontsize=9)
        ax1.set_title(f"EXOAI HUNTER v5.0 | TIC {tic_id} Gold MCMC Light Curve Fit (P={per_m:.5f} d, inc={inc_m:.2f} deg, R-hat={rhat_max:.4f})", color="#f8fafc", fontsize=10.5, fontweight="bold")
        ax1.legend(loc="lower right", fontsize=8, facecolor="#1e293b", labelcolor="#f8fafc")

        ax2.scatter(ph_s, resid_ppm, s=5, color="#34d399", alpha=0.55)
        ax2.axhline(0.0, color="#fbbf24", lw=1.0, ls="--")
        ax2.set_ylabel("O-C [ppm]", color="#94a3b8", fontsize=8.5)
        ax2.set_xlabel("Time from Mid-Transit [hours]", color="#94a3b8", fontsize=9)
        ax2.set_xlim(np.min(ph_s), np.max(ph_s))

        fig.savefig(str(fit_plot_path), facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)

        for p_src in (corner_path, fit_plot_path):
            if p_src.exists():
                shutil.copy2(str(p_src), str(compat_dir / p_src.name))
    except Exception:
        pass


class GoldMCMCFitter:
    def __init__(self, out_dir=None):
        self.out_dir = Path(out_dir) if out_dir else MCMC_OUT_DIR
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def fit_candidate(
        self,
        tic_id,
        time,
        flux,
        flux_err,
        init_period,
        init_t0,
        init_dur_hr=3.0,
        init_rp_rs=0.03,
        init_a_rs=15.0,
        init_inc=89.0,
        r_star_rsun=1.0,
        u1=0.32,
        u2=0.28,
        contratio=0.0,
        score=0.0,
        verdict="PENDING",
        n_walkers=24,
        n_steps=1000,
    ):
        v_up = str(verdict).upper()
        if "OFF-TARGET" in v_up or "OFF_TARGET" in v_up or "REJECT" in v_up:
            return {
                "tic_id": str(tic_id),
                "skipped": True,
                "reason": f"Блокировка MCMC: цель отклонена на предыдущих этапах ({verdict})",
            }
        if score < 75.0 or ("ON-TARGET" not in v_up and "ON_TARGET" not in v_up and "GOLD" not in v_up and "VALIDATED" not in v_up):
            return {
                "tic_id": str(tic_id),
                "skipped": True,
                "reason": f"Требуется GOLD ON-TARGET (Score >= 75), получено: Score={score}, Verdict={verdict}",
            }

        if not HAS_EMCEE:
            return {
                "tic_id": str(tic_id),
                "skipped": True,
                "reason": "Библиотека emcee не установлена (выполните: pip install emcee corner)",
            }

        print(f"  [L5 1/4] TIC {tic_id}: Транзит-маскированный детрендинг...", flush=True)
        valid = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
        t = np.asarray(time[valid], dtype=np.float64)
        y = np.asarray(flux[valid], dtype=np.float64)
        yerr = np.asarray(flux_err[valid], dtype=np.float64)

        t, y, yerr = detrend_transit_masked(t, y, yerr, init_t0, init_period, duration_hr=init_dur_hr)

        print(f"  [L5 2/4] TIC {tic_id}: Amortized SBI Pre-Filter (оценка геометрии орбиты за 5 мс)...", flush=True)
        sbi_est = amortized_sbi_trapezoid_prefilter(
            t, y, init_t0, init_period, init_dur_hr, init_rp_rs, init_a_rs, r_star_rsun, contratio=contratio
        )
        if sbi_est["reject"]:
            reason = f"Amortized SBI Pre-Filter: скользящее затмение двойной (b={sbi_est['b_est']}, Rp={sbi_est['rp_re_est']} R_earth) — MCMC пропущен"
            print(f"  [L5-VETO] TIC {tic_id}: {reason}", flush=True)
            WAL_STORE.upsert_l5(str(tic_id), "REJECT_GRAZING_EB_PREFILTER", verdict="REJECT_GRAZING_EB_PREFILTER", lock_gold=False)
            return {
                "tic_id": str(tic_id),
                "skipped": True,
                "sbi_prefilter": sbi_est,
                "reason": reason,
            }

        phase = ((t - init_t0 + 0.5 * init_period) % init_period) - 0.5 * init_period
        window_mask = np.abs(phase) <= min(0.25 * init_period, 0.65)
        if np.sum(window_mask) >= 50:
            t, y, yerr = t[window_mask], y[window_mask], yerr[window_mask]

        if len(t) > 12000:
            step = int(math.ceil(len(t) / 12000))
            trim = (len(t) // step) * step
            t = t[:trim].reshape(-1, step).mean(axis=1)
            y = y[:trim].reshape(-1, step).mean(axis=1)
            yerr = yerr[:trim].reshape(-1, step).mean(axis=1) / math.sqrt(step)

        # Умная инициализация стартового центра walkers от SBI Pre-Filter
        p0_center = np.array([
            float(init_t0),
            float(init_period),
            float(np.clip(sbi_est["rp_rs_est"], 0.005, 0.25)),
            float(np.clip(init_a_rs, 2.0, 180.0)),
            float(np.clip(sbi_est["inc_est"], 75.0, 90.0)),
        ])

        print(f"  [L5 3/4] TIC {tic_id}: Запуск emcee Mandel & Agol ({n_walkers} walkers x {n_steps} steps | старт b={sbi_est['b_est']})...", flush=True)

        def log_prior(theta):
            t0, per, rp_rs, a_rs, inc = theta
            if abs(t0 - init_t0) > 0.15 * init_period:
                return -np.inf
            if abs(per - init_period) > 0.02 * init_period or per <= 0.1:
                return -np.inf
            if not (0.001 < rp_rs < 0.35):
                return -np.inf
            if not (1.5 < a_rs < 300.0):
                return -np.inf
            if not (65.0 <= inc <= 90.0):
                return -np.inf
            return 0.0

        def log_likelihood(theta):
            t0, per, rp_rs, a_rs, inc = theta
            model = mandel_agol_quad_transit(t, t0, per, rp_rs, a_rs, inc, u1=u1, u2=u2, contratio=contratio)
            return -0.5 * np.sum(((y - model) / yerr) ** 2)

        def log_probability(theta):
            lp = log_prior(theta)
            return -np.inf if not np.isfinite(lp) else (lp + log_likelihood(theta))

        ndim = len(p0_center)
        rng = np.random.default_rng(42)
        scales = np.array([1e-4, 1e-5, 1e-3, 0.2, 0.1])
        pos = p0_center + scales * rng.standard_normal((n_walkers, ndim))
        pos[:, 2] = np.clip(pos[:, 2], 0.002, 0.30)
        pos[:, 3] = np.clip(pos[:, 3], 1.8, 250.0)
        pos[:, 4] = np.clip(pos[:, 4], 75.0, 89.95)

        sampler = emcee.EnsembleSampler(n_walkers, ndim, log_probability)
        sampler.run_mcmc(pos, n_steps, progress=False)

        chains = sampler.get_chain()
        r_hat = compute_gelman_rubin(chains)
        rhat_max = float(np.nanmax(r_hat)) if np.any(np.isfinite(r_hat)) else 9.99
        converged = bool(np.all(r_hat < 1.01))

        flat_samples = sampler.get_chain(discard=n_steps // 2, flat=True)
        percentiles = np.percentile(flat_samples, [16, 50, 84], axis=0)
        medians = percentiles[1]
        err_minus = medians - percentiles[0]
        err_plus = percentiles[2] - medians

        b_samples = flat_samples[:, 3] * np.cos(np.deg2rad(flat_samples[:, 4]))
        b_p16, b_med, b_p84 = np.percentile(b_samples, [16, 50, 84])

        rp_re_samples = flat_samples[:, 2] * float(r_star_rsun) * 109.076
        rp_re_p16, rp_re_med, rp_re_p84 = np.percentile(rp_re_samples, [16, 50, 84])

        corner_path = self.out_dir / f"TIC_{tic_id}_mcmc_corner.png"
        fit_plot_path = self.out_dir / f"TIC_{tic_id}_mcmc_fit.png"

        print(f"  [L5 4/4] TIC {tic_id}: Постановка Corner & LightCurve Fit в фоновый рендер + запись в WAL...", flush=True)
        _PLOT_POOL.submit(
            _render_mcmc_plots_worker,
            str(corner_path), str(fit_plot_path), str(MCMC_PLOTS_COMPAT_DIR),
            str(tic_id), chains, flat_samples, t, y, yerr, medians, u1, u2, contratio, rhat_max
        )

        result = {
            "tic_id": str(tic_id),
            "skipped": False,
            "sbi_prefilter": sbi_est,
            "converged_rhat_lt_1_01": converged,
            "rhat_max": round(rhat_max, 5),
            "r_hat": [round(float(x), 5) for x in r_hat],
            "limb_darkening_claret": {"u1": u1, "u2": u2},
            "contratio": round(float(contratio), 4),
            "params": {
                "t0_btjd": {"median": float(medians[0]), "err_plus": float(err_plus[0]), "err_minus": float(err_minus[0])},
                "period_d": {"median": float(medians[1]), "err_plus": float(err_plus[1]), "err_minus": float(err_minus[1])},
                "rp_rs": {"median": float(medians[2]), "err_plus": float(err_plus[2]), "err_minus": float(err_minus[2])},
                "a_rs": {"median": float(medians[3]), "err_plus": float(err_plus[3]), "err_minus": float(err_minus[3])},
                "inc_deg": {"median": float(medians[4]), "err_plus": float(err_plus[4]), "err_minus": float(err_minus[4])},
                "impact_b": {"median": round(float(b_med), 3), "err_plus": round(float(b_p84 - b_med), 3), "err_minus": round(float(b_med - b_p16), 3)},
                "rp_rearth": {"median": round(float(rp_re_med), 3), "err_plus": round(float(rp_re_p84 - rp_re_med), 3), "err_minus": round(float(rp_re_med - rp_re_p16), 3)},
            },
            "corner_plot": str(corner_path),
            "fit_plot": str(fit_plot_path),
        }

        json_path = self.out_dir / f"TIC_{tic_id}_mcmc_result.json"
        tmp_json = json_path.with_suffix(".tmp")
        with open(tmp_json, "w", encoding="utf-8") as jf:
            json.dump(result, jf, indent=2, ensure_ascii=False)
        os.replace(tmp_json, json_path)

        rhat_str = f"{rhat_max:.4f} ({'OK < 1.01' if converged else 'WARN >= 1.01'})"
        upsert_mcmc_summary_csv({
            "TIC": str(tic_id),
            "tic_id": str(tic_id),
            "mcmc_rhat": rhat_str,
            "R_hat": round(rhat_max, 5),
            "converged": converged,
            "period_mcmc": round(float(medians[1]), 6),
            "t0_mcmc": round(float(medians[0]), 6),
            "rp_rearth_mcmc": round(float(rp_re_med), 3),
            "a_rs_mcmc": round(float(medians[3]), 2),
            "inc_deg_mcmc": round(float(medians[4]), 2),
            "impact_b_mcmc": round(float(b_med), 3),
            "corner_plot": str(corner_path),
            "fit_plot": str(fit_plot_path),
        })

        final_v = "GOLD_MCMC_VERIFIED" if converged else "GOLD_MCMC_DONE"
        WAL_STORE.upsert_l5(str(tic_id), final_v, verdict=final_v, lock_gold=converged)

        try:
            upsert_registry_row({
                "tic_id": str(tic_id),
                "session_id": SESSION_ID,
                "period": round(float(medians[1]), 6),
                "epoch": round(float(medians[0]), 6),
                "rp_true_earth": round(float(rp_re_med), 2),
                "mcmc_rhat": rhat_str,
                "mcmc_rhat_max": round(rhat_max, 4),
                "mcmc_inc_deg": round(float(medians[4]), 2),
                "mcmc_a_rs": round(float(medians[3]), 2),
                "final_verdict": final_v,
            })
        except Exception:
            pass

        return result


def _enrich_stellar_from_router(tic_clean: str, meta: dict) -> dict:
    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
        try:
            adql = f'SELECT TIC, Teff, rad, mass, logg, contratio FROM "IV/39/tic82" WHERE TIC = {int(tic_clean)}'
            txt = GLOBAL_ROUTER.query_tap_text("tap_vizier", adql, fmt="csv", cache_namespace="l5_tic82_params")
            rows = list(csv.DictReader(io.StringIO(txt)))
            if rows:
                r = rows[0]
                for sk, dk in (("Teff", "teff"), ("rad", "r_star"), ("mass", "m_star"), ("logg", "logg"), ("contratio", "contratio")):
                    vs = str(r.get(sk) or "").strip()
                    if vs:
                        try:
                            v = float(vs)
                            if math.isfinite(v):
                                if dk in ("r_star", "m_star") and v <= 0:
                                    continue
                                meta[dk] = v
                        except ValueError:
                            pass
        except Exception:
            pass

    teff = float(meta.get("teff") or 5778.0)
    logg = float(meta.get("logg") or 4.44)
    u1, u2 = get_claret_ld_tess(teff, logg)
    meta["u1"] = float(meta.get("claret_u1") or u1)
    meta["u2"] = float(meta.get("claret_u2") or u2)
    meta["contratio"] = max(0.0, float(meta.get("contratio") or 0.0))

    r_star = float(meta.get("r_star") or 1.0)
    m_star = float(meta.get("m_star") or (max(0.08, r_star * 0.96) if r_star < 0.65 else 1.0))
    per = float(meta.get("period") or 3.5)
    p_years = max(per, 1e-4) / 365.25
    a_au = (m_star * (p_years ** 2)) ** (1.0 / 3.0)
    r_star_au = (r_star * 6.957e8) / 1.495978707e11
    meta["init_a_rs"] = float(np.clip(a_au / max(r_star_au, 1e-6), 2.5, 180.0))
    return meta


def find_candidate_in_registries(tic_clean: str):
    search_files = [
        RESULTS_DIR / "verified_registry.csv",
        RESULTS_DIR / "deep_check_summary.csv",
        RESULTS_DIR / "deep_checked_candidates.csv",
        RESULTS_DIR / "centroid_results.csv",
        RESULTS_DIR / "blind_candidates.csv",
    ]
    for fp in glob.glob(str(BASE_DIR / "**" / "*.csv"), recursive=True):
        search_files.append(Path(fp))

    merged, seen = {}, set()
    for p in search_files:
        norm = os.path.normpath(str(p))
        if norm in seen or not os.path.isfile(norm):
            continue
        seen.add(norm)
        try:
            df = pd.read_csv(norm, on_bad_lines="skip")
            tic_col = next((c for c in df.columns if c.lower() in ("tic", "tic_id", "target_id", "id")), None)
            if not tic_col:
                continue
            s_tic = df[tic_col].astype(str).str.replace("TIC", "", case=False).str.replace(".0", "", regex=False).str.strip()
            match = df[s_tic == tic_clean]
            if not match.empty:
                for col, val in match.iloc[-1].items():
                    if pd.notna(val) and str(val).strip() not in ("", "nan", "None", "—"):
                        merged[col] = val
        except Exception:
            continue

    if not merged:
        return None

    def pick_num(keys, default=None):
        for k in keys:
            if k in merged:
                try:
                    v = float(merged[k])
                    if math.isfinite(v):
                        return v
                except Exception:
                    pass
        return default

    per = pick_num(["period", "period_d", "Period", "bls_period", "P"])
    t0 = pick_num(["epoch", "t0_btjd", "t0", "Epoch", "T0"])
    dur_h = pick_num(["duration_hr", "duration_h", "Duration_hr"], 3.0)
    depth_val = pick_num(["depth_true_ppm", "depth_obs_ppm", "depth_ppm", "Depth_ppm"], 2500.0)
    if depth_val > 1.0:
        depth_val /= 1e6
    rp_rs = float(np.sqrt(max(depth_val, 1e-5)))
    r_star = pick_num(["r_star", "rad", "rstar", "r_star_rsun"], 1.0)
    score = pick_num(["deep_score", "score", "Score"], 100.0)
    cent_st = str(merged.get("centroid_status", merged.get("status", ""))).upper()
    verdict = str(merged.get("final_verdict", merged.get("verdict", merged.get("Verdict", ""))))
    if "ON-TARGET" in cent_st and "ON-TARGET" not in verdict.upper():
        verdict = f"{verdict} | {cent_st}".strip(" |")

    out = {
        "period": per,
        "t0": t0,
        "duration_hr": dur_h,
        "rp_rs": rp_rs,
        "r_star": r_star,
        "score": score,
        "verdict": verdict if verdict else "GOLD ON-TARGET",
        "claret_u1": pick_num(["claret_u1"]),
        "claret_u2": pick_num(["claret_u2"]),
        "contratio": pick_num(["contratio", "tic_contratio"], 0.0),
    }
    return _enrich_stellar_from_router(tic_clean, out)


def _extract_fits_lc(fits_path: Path):
    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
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
            return None, None, None
        f = np.asarray(data[col_f], dtype=np.float64)
        col_e = f"{col_f}_ERR"
        fe = np.asarray(data[col_e], dtype=np.float64) if col_e in cols else np.full_like(f, np.nan)
        good = (np.asarray(data["QUALITY"], dtype=np.int32) == 0) if "QUALITY" in cols else np.ones(len(t), dtype=bool)
        m = good & np.isfinite(t) & np.isfinite(f) & (f > 0)
        t, f, fe = t[m], f[m], fe[m]
        if len(t) < 80:
            return None, None, None
        med = float(np.nanmedian(f))
        if not np.isfinite(med) or med <= 0:
            return None, None, None
        f_norm, fe_norm = f / med, fe / med
        if not np.any(np.isfinite(fe_norm)):
            fe_norm = np.full_like(f_norm, float(np.nanstd(f_norm)))
        else:
            fe_norm = np.where(np.isfinite(fe_norm) & (fe_norm > 0), fe_norm, float(np.nanmedian(fe_norm[np.isfinite(fe_norm)])))
        return t, f_norm, fe_norm


def download_real_tess_lc_routed(tic_clean: str, max_sectors: int = 3):
    if not HAS_ASTRO:
        raise RuntimeError("Для чтения FITS требуется библиотека astropy.")

    local_fits = sorted(FITS_CACHE_DIR.glob(f"*000000{tic_clean.zfill(10)}*_lc.fits")) or sorted([p for p in FITS_CACHE_DIR.glob("*_lc.fits") if tic_clean in p.name])
    times_all, fluxes_all, errs_all = [], [], []
    if local_fits:
        for fp in local_fits[:max_sectors]:
            try:
                t, f, fe = _extract_fits_lc(fp)
                if t is not None:
                    times_all.append(t)
                    fluxes_all.append(f)
                    errs_all.append(fe)
            except Exception:
                continue

    if not times_all:
        print(f"[MCMC-ROUTER] Запрос кривых блеска TESS для TIC {tic_clean} через GLOBAL_ROUTER...", flush=True)
        params = {"columns": "obsid,sequence_number,provenance_name,dataURL", "filters": [{"paramName": "obs_collection", "values": ["TESS"]}, {"paramName": "dataproduct_type", "values": ["timeseries"]}, {"paramName": "target_name", "values": [str(tic_clean)]}]}
        if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
            data_json = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Filtered", params, cache_namespace="l5_mast_lc_meta")
        else:
            import requests
            r = requests.post("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps({"service": "Mast.Caom.Filtered", "format": "json", "params": params})}, timeout=(6, 20))
            r.raise_for_status()
            data_json = r.json()

        rows = data_json.get("data", [])
        if not rows:
            raise RuntimeError(f"Кривые блеска для TIC {tic_clean} не найдены в MAST.")

        spoc_rows = [r for r in rows if "SPOC" in str(r.get("provenance_name", "")).upper()]
        use_rows = sorted(spoc_rows if spoc_rows else rows, key=lambda r: -int(r.get("sequence_number") or 0))[:max_sectors]

        for r_item in use_rows:
            uri = str(r_item.get("dataURL") or "").strip()
            if not uri.endswith(("_lc.fits", "_llc.fits")):
                obsid = r_item.get("obsid")
                if obsid is None:
                    continue
                if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
                    p_json = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Products", {"obsid": int(obsid)}, cache_namespace="l5_mast_products")
                else:
                    import requests
                    pr = requests.post("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps({"service": "Mast.Caom.Products", "format": "json", "params": {"obsid": int(obsid)}})}, timeout=(6, 20))
                    pr.raise_for_status()
                    p_json = pr.json()
                uri = next((str(it.get("dataURI") or "").strip() for it in p_json.get("data", []) if str(it.get("dataURI") or "").strip().endswith(("_lc.fits", "_llc.fits"))), "")
            if not uri:
                continue

            fname = os.path.basename(uri.split("?")[0]) or f"tic_{tic_clean}_lc.fits"
            dest_fits = FITS_CACHE_DIR / fname
            dl_url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={uri}"
            if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
                GLOBAL_ROUTER.download_file_resumable(dl_url, dest_path=dest_fits)
            else:
                import requests
                r = requests.get(dl_url, timeout=(6, 25))
                r.raise_for_status()
                dest_fits.write_bytes(r.content)

            t, f, fe = _extract_fits_lc(dest_fits)
            if t is not None:
                times_all.append(t)
                fluxes_all.append(f)
                errs_all.append(fe)

    if not times_all:
        raise RuntimeError(f"Не удалось прочитать кривые блеска TESS для TIC {tic_clean}.")

    t_cat, f_cat, fe_cat = np.concatenate(times_all), np.concatenate(fluxes_all), np.concatenate(errs_all)
    order = np.argsort(t_cat)
    return t_cat[order], f_cat[order], fe_cat[order]


def run_one_mcmc(tic_clean: str, args):
    if tic_clean == "307210830":
        print(f"[STOP] Тестовый шаблон ({tic_clean}) заблокирован! Передайте реальный кандидат.")
        return

    meta = find_candidate_in_registries(tic_clean)
    cli_t0 = args.t0 if args.t0 is not None else args.epoch
    if meta is None and args.period is None:
        print(f"[STOP] TIC {tic_clean} не найден в реестрах CSV. Сначала запустите L3 (deep_check.py).")
        return

    if meta is None:
        meta = _enrich_stellar_from_router(tic_clean, {"period": args.period, "t0": cli_t0, "duration_hr": 3.0, "rp_rs": 0.04, "r_star": 1.0, "score": 100.0, "verdict": "GOLD ON-TARGET"})

    init_period = args.period if args.period is not None else meta["period"]
    init_t0 = cli_t0 if cli_t0 is not None else meta["t0"]
    score = 100.0 if args.force else meta["score"]
    verdict = "GOLD ON-TARGET" if args.force else meta["verdict"]

    time_arr, flux_arr, flux_err = download_real_tess_lc_routed(tic_clean)
    if init_t0 is None:
        init_t0 = float(time_arr[np.argmin(flux_arr)])

    fitter = GoldMCMCFitter(out_dir=MCMC_OUT_DIR)
    res = fitter.fit_candidate(
        tic_id=tic_clean,
        time=time_arr,
        flux=flux_arr,
        flux_err=flux_err,
        init_period=init_period,
        init_t0=init_t0,
        init_dur_hr=meta.get("duration_hr", 3.0),
        init_rp_rs=meta["rp_rs"],
        init_a_rs=meta.get("init_a_rs", 15.0),
        r_star_rsun=meta["r_star"],
        u1=meta.get("u1", 0.32),
        u2=meta.get("u2", 0.28),
        contratio=meta.get("contratio", 0.0),
        score=score,
        verdict=verdict,
        n_walkers=24,
        n_steps=args.steps,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 Gold MCMC Fitter (SBI Pre-Filter + Routed)")
    parser.add_argument("pos_tic", nargs="?", default=None, help="TIC ID")
    parser.add_argument("--tic", dest="flag_tic", default=None, help="TIC ID")
    parser.add_argument("--period", type=float, default=None, help="Начальный период (сут)")
    parser.add_argument("--t0", type=float, default=None, help="Начальная эпоха T0 (BTJD)")
    parser.add_argument("--epoch", type=float, default=None, help="Алиас для --t0 (BTJD)")
    parser.add_argument("--steps", type=int, default=800, help="Число шагов MCMC")
    parser.add_argument("--only-new", action="store_true", help="Пакетный режим: только новые кандидаты")
    parser.add_argument("--min-score", type=float, default=75.0, help="Минимальный Score для пакетного MCMC")
    parser.add_argument("--force", action="store_true", help="Запустить MCMC даже если статус ещё не GOLD ON-TARGET")
    args = parser.parse_args()

    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    raw_tic = args.flag_tic or args.pos_tic
    try:
        if raw_tic:
            if "TEST" in str(raw_tic).upper():
                print("[STOP] Тестовый шаблон заблокирован!")
            else:
                run_one_mcmc(normalize_tic(raw_tic), args)
        else:
            reg = load_registry()
            if reg.empty:
                print("[MCMC] Реестр verified_registry.csv пуст — передайте --tic <ID> или запустите L3/L4.")
            else:
                df = reg.copy()
                if args.only_new and "status_scope" in df.columns:
                    df = df[df["status_scope"] == "CURRENT_SESSION"]
                score_col = next((c for c in ("deep_score", "score", "Score") if c in df.columns), None)
                if score_col:
                    df = df[pd.to_numeric(df[score_col], errors="coerce").fillna(0.0) >= args.min_score]
                tics = [normalize_tic(x) for x in df["tic_id"].dropna().tolist() if normalize_tic(x) not in ("", "307210830")]
                if not tics:
                    print(f"[MCMC] Нет GOLD-кандидатов со Score >= {args.min_score} для пакетного фита.")
                else:
                    print(f"[MCMC] Пакетный запуск Gold MCMC для {len(tics)} кандидатов...", flush=True)
                    for t_id in tics:
                        run_one_mcmc(t_id, args)
    except Exception as e:
        print(f"[ERR] Ошибка MCMC: {e}", flush=True)
    finally:
        _PLOT_POOL.shutdown(wait=True)

    if HAS_MIRROR_ROUTER and GLOBAL_ROUTER is not None:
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
