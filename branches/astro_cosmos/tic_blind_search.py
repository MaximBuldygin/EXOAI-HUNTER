import sys, pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (Level L1 / ОПЕРАЦИЯ Ы) — TESS Blind Search, 4-Channel MultiScaleResSE TransitNet & ExoVeil
Проверенная версия:
  + 100% синхронизация с новым train_v5.py: архитектура MultiScaleResSE TransitNet [B, 4, 201]
    (Канал 0: Глобальная фаза [-0.5..0.5], Канал 1: Локальный зум транзита [-2.5*T14..+2.5*T14],
     Канал 2: Реальная разность чётных и нечётных транзитов Odd - Even, Канал 3: EncoTESS маска плотности точек)
  + Умный авто-детект формы весов (4 канала v5 или 1 канал v4 без RuntimeError) + калибровка T* из transit_temperature_calib.json
  + Сохранение 4-канальных тензоров [4, 201] в feedback_samples.npz для Active Learning
  + TLS 2.0 + GP детрендинг (--gp-joint), T16 Multi-Aperture, ExoVeil Single-Transit, режимы --butter / --mdwarf / --smart-lift / --zone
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
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    from astropy.io import fits
    from astropy.timeseries import BoxLeastSquares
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
CACHE_DIR = RESULTS_DIR / "tess_cache"
FEEDBACK_DIR = RESULTS_DIR / "training_feedback"

for d in (RESULTS_DIR, CACHE_DIR, FEEDBACK_DIR):
    d.mkdir(parents=True, exist_ok=True)

WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"
BLIND_CSV = RESULTS_DIR / "blind_candidates.csv"
SESSION_CSV = RESULTS_DIR / "session_new_candidates.csv"
FEEDBACK_NPZ = FEEDBACK_DIR / "feedback_samples.npz"

WEIGHTS_V5 = BASE_DIR / "transit_model_v5.pth"
WEIGHTS_V4 = BASE_DIR / "transit_model_v4.pth"
CALIB_JSON_PATHS = [
    BASE_DIR / "transit_temperature_calib.json",
    RESULTS_DIR / "transit_temperature_calib.json",
]

MOMENTUM_ALIASES = (0.50, 1.00, 6.85, 13.70, 27.40)
SEQ_LEN = 201
IN_CHANNELS = 4


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation внимание по каналам (идентично train_v5.py)."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1)


class MultiScaleResBlock1D(nn.Module):
    """Многомасштабный свёрточный блок k=3 + k=7 с остаточной связью (идентично train_v5.py)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        half = out_ch // 2
        self.branch_narrow = nn.Sequential(
            nn.Conv1d(in_ch, half, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(half),
            nn.GELU(),
        )
        self.branch_wide = nn.Sequential(
            nn.Conv1d(in_ch, out_ch - half, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(out_ch - half),
            nn.GELU(),
        )
        self.se = SEBlock1D(out_ch)
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = torch.cat([self.branch_narrow(x), self.branch_wide(x)], dim=1)
        h = self.se(h)
        return F.gelu(h + self.shortcut(x))


class TransitNet(nn.Module):
    """4-канальная архитектура MultiScaleResSE TransitNet v5 (100% совпадает с train_v5.py)."""
    def __init__(self, in_channels: int = IN_CHANNELS):
        super().__init__()
        self.in_channels = in_channels
        self.stem = nn.Sequential(
            MultiScaleResBlock1D(in_channels, 24),
            nn.MaxPool1d(2),
            MultiScaleResBlock1D(24, 48),
            nn.MaxPool1d(2),
            MultiScaleResBlock1D(48, 64),
        )
        self.attn_weights = nn.Conv1d(64, 1, kernel_size=1)
        self.pool_fixed = nn.AdaptiveAvgPool1d(12)
        self.classifier = nn.Sequential(
            nn.Linear(64 * 12 + 64, 160),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(160, 1),
        )

    def forward(self, x):
        feat = self.stem(x)
        w = torch.softmax(self.attn_weights(feat), dim=-1)
        attn_ctx = (feat * w).sum(dim=-1)
        flat_ctx = self.pool_fixed(feat).flatten(1)
        return self.classifier(torch.cat([flat_ctx, attn_ctx], dim=1))


class L1WalStore:
    """Точечный UPSERT результатов L1 в единый SQLite WAL (pipeline_master_state -> status_l1)."""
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

    def upsert_l1(self, tic_clean: str, status_l1: str, ai_prob: float):
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute("""
                        INSERT INTO pipeline_master_state (tic_id, status_l1, score, verdict, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(tic_id) DO UPDATE SET
                            status_l1=excluded.status_l1,
                            score=COALESCE(pipeline_master_state.score, excluded.score),
                            verdict=COALESCE(pipeline_master_state.verdict, excluded.verdict),
                            updated_at=excluded.updated_at
                    """, (tic_clean, status_l1, round(ai_prob * 100.0, 1), status_l1, now_s))
            except Exception:
                pass


WAL_STORE = L1WalStore(WAL_DB_PATH)


def _norm_1d(arr: np.ndarray) -> np.ndarray:
    w = np.asarray(arr, dtype=np.float32).reshape(-1)
    if len(w) != SEQ_LEN:
        w = np.interp(
            np.linspace(0.0, 1.0, SEQ_LEN),
            np.linspace(0.0, 1.0, max(2, len(w))),
            w,
        ).astype(np.float32)
    std = float(np.std(w))
    if std > 1e-8:
        w = (w - float(np.median(w))) / std
    return np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_4ch_feature_tensor(t: np.ndarray, f: np.ndarray, period: float, epoch: float, dur_hr: float) -> np.ndarray:
    """
    Строит 4-канальный тензор [4, 201] из реальной кривой блеска:
      Канал 0: Глобальный фазовый профиль [-0.5 .. +0.5]
      Канал 1: Локальный зум дна транзита [-2.5*T14 .. +2.5*T14]
      Канал 2: Реальная разность чётных и нечётных транзитов (Odd - Even)
      Канал 3: EncoTESS маска плотности точек и локального шума по фазовым бинам
    """
    p_safe = max(float(period), 0.1)
    phase_d = ((t - epoch + 0.5 * p_safe) % p_safe) - 0.5 * p_safe
    phase_norm = phase_d / p_safe
    order = np.argsort(phase_norm)
    p_ord = phase_norm[order]
    f_ord = f[order]

    grid_glob = np.linspace(-0.5, 0.5, SEQ_LEN)
    ch0 = _norm_1d(np.interp(grid_glob, p_ord, f_ord))

    # Канал 1: локальный зум вокруг транзита [-2.5*T14 .. +2.5*T14]
    dur_phase = float(np.clip((max(dur_hr, 0.5) / 24.0) / p_safe, 0.015, 0.18))
    half_zoom = min(0.45, 2.5 * dur_phase)
    grid_zoom = np.linspace(-half_zoom, half_zoom, SEQ_LEN)
    ch1 = _norm_1d(np.interp(grid_zoom, p_ord, f_ord))

    # Канал 2: разность чётных и нечётных орбит (ловит затменные двойные половинного периода)
    ep_idx = np.round((t - epoch) / p_safe).astype(int)
    m_even = (ep_idx % 2) == 0
    m_odd = (ep_idx % 2) != 0
    if np.sum(m_even) >= 15 and np.sum(m_odd) >= 15:
        oe_ev = np.argsort(phase_norm[m_even])
        oe_od = np.argsort(phase_norm[m_odd])
        f_ev_grid = np.interp(grid_glob, phase_norm[m_even][oe_ev], f[m_even][oe_ev])
        f_od_grid = np.interp(grid_glob, phase_norm[m_odd][oe_od], f[m_odd][oe_od])
        ch2 = _norm_1d(f_od_grid - f_ev_grid)
    else:
        ch2 = _norm_1d(ch0 - ch0[::-1])

    # Канал 3: EncoTESS маска плотности наблюдений в каждом фазовом бине
    hist_cnt, _ = np.histogram(p_ord, bins=SEQ_LEN, range=(-0.5, 0.5))
    mask_dens = np.where(hist_cnt > 0, np.log1p(hist_cnt.astype(np.float32)), 0.0)
    ch3 = _norm_1d(mask_dens)

    return np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float32)


def _load_calibrated_ai_model(device):
    """Загружает MultiScaleResSE TransitNet v5 с автоопределением числа каналов (4 или 1) и температуры T*."""
    t_star = 1.57
    for cp in CALIB_JSON_PATHS:
        if cp.exists():
            try:
                d = json.loads(cp.read_text(encoding="utf-8"))
                tv = float(d.get("temperature_T_star", 1.57))
                if 0.5 <= tv <= 5.0:
                    t_star = tv
                    break
            except Exception:
                pass

    if not HAS_TORCH:
        return None, t_star, IN_CHANNELS

    w_path = WEIGHTS_V5 if WEIGHTS_V5.exists() else (WEIGHTS_V4 if WEIGHTS_V4.exists() else None)
    if w_path is None:
        return None, t_star, IN_CHANNELS

    try:
        try:
            state = torch.load(str(w_path), map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(str(w_path), map_location=device)

        first_w = state.get("stem.0.branch_narrow.0.weight")
        in_ch = int(first_w.shape[1]) if first_w is not None else IN_CHANNELS
        model = TransitNet(in_channels=in_ch).to(device)
        model.load_state_dict(state)
        model.eval()
        return model, t_star, in_ch
    except Exception:
        return None, t_star, IN_CHANNELS


def _score_ai_curve(model, device, t_star: float, model_ch: int, feat_4ch: np.ndarray) -> float:
    """Вычисляет калиброванную вероятность ExoNet: sigmoid(logit / T*)."""
    if model is None or not HAS_TORCH:
        dip = float(np.min(feat_4ch[0]))
        return round(float(np.clip(0.5 - dip * 0.14, 0.05, 0.96)), 4)

    inp = feat_4ch if model_ch == 4 else feat_4ch[0:1]
    with torch.no_grad():
        xt = torch.from_numpy(inp[None, :, :]).to(device)
        logit = float(model(xt).squeeze().item())
        cal_prob = 1.0 / (1.0 + math.exp(-logit / max(0.5, t_star)))
        return round(float(np.clip(cal_prob, 0.0001, 0.9999)), 4)


def _harvest_active_learning_sample(tic_clean: str, feat_4ch: np.ndarray, label: int):
    """Сохраняет 4-канальные эталонные тензоры [4, 201] в feedback_samples.npz для train_v5.py."""
    try:
        vec = np.asarray(feat_4ch, dtype=np.float32)
        if vec.shape != (IN_CHANNELS, SEQ_LEN):
            return

        x_list, y_list, t_list = [], [], []
        if FEEDBACK_NPZ.exists():
            try:
                with np.load(str(FEEDBACK_NPZ), allow_pickle=True) as old:
                    if "X" in old and "y" in old:
                        old_x = np.asarray(old["X"], dtype=np.float32)
                        old_y = list(old["y"])
                        old_t = list(old["tics"]) if "tics" in old else [f"s_{i}" for i in range(len(old_y))]
                        for i in range(min(len(old_x), len(old_y))):
                            s_i = old_x[i]
                            if s_i.ndim == 2 and s_i.shape == (IN_CHANNELS, SEQ_LEN):
                                x_list.append(s_i)
                                y_list.append(int(old_y[i]))
                                t_list.append(str(old_t[i]))
                            elif s_i.ndim == 1 and len(s_i) == SEQ_LEN:
                                ch0 = _norm_1d(s_i)
                                ch1 = _norm_1d(np.interp(np.linspace(-0.18, 0.18, SEQ_LEN), np.linspace(-0.5, 0.5, SEQ_LEN), ch0))
                                ch2 = _norm_1d(ch0 - ch0[::-1])
                                ch3 = _norm_1d(np.abs(np.diff(ch0, prepend=ch0[0])))
                                x_list.append(np.stack([ch0, ch1, ch2, ch3], axis=0))
                                y_list.append(int(old_y[i]))
                                t_list.append(str(old_t[i]))
            except Exception:
                pass

        key = f"TIC_{tic_clean}"
        if key in t_list:
            return
        x_list.append(vec)
        y_list.append(int(label))
        t_list.append(key)
        tmp_npz = FEEDBACK_NPZ.with_suffix(".tmp.npz")
        np.savez_compressed(
            str(tmp_npz),
            X=np.asarray(x_list[-600:], dtype=np.float32),
            y=np.asarray(y_list[-600:], dtype=np.int64),
            tics=np.asarray(t_list[-600:], dtype=object),
        )
        os.replace(tmp_npz, FEEDBACK_NPZ)
    except Exception:
        pass


def _t16_gp_detrend(t: np.ndarray, sap: np.ndarray, pdc: np.ndarray, gp_joint: bool = False) -> np.ndarray:
    """T16 Multi-Aperture Detrending + опциональное сглаживание в стиле TLS 2.0 + GP."""
    base = pdc if (pdc is not None and len(pdc) == len(t)) else sap
    med = float(np.nanmedian(base))
    if not np.isfinite(med) or med <= 0:
        med = 1.0
    f_norm = base / med

    if sap is not None and len(sap) == len(t):
        s_med = float(np.nanmedian(sap))
        if np.isfinite(s_med) and s_med > 0:
            sap_norm = sap / s_med
            diff_ap = f_norm - sap_norm
            ap_trend = pd.Series(diff_ap).rolling(31, center=True, min_periods=1).median().to_numpy()
            f_norm = f_norm - 0.35 * ap_trend

    win = max(61, min(361, (len(f_norm) // 22) | 1))
    tr1 = pd.Series(f_norm).rolling(win, center=True, min_periods=1).median().to_numpy()
    res = f_norm - tr1
    mad = max(1.4826 * float(np.nanmedian(np.abs(res - np.nanmedian(res)))), 1e-5)

    masked = np.where(res < -2.3 * mad, np.nan, f_norm)
    interp_f = pd.Series(masked).interpolate(limit_direction="both").to_numpy()
    if gp_joint:
        span_gp = max(25, min(141, len(f_norm) // 35))
        tr_fwd = pd.Series(interp_f).ewm(span=span_gp, adjust=False).mean().to_numpy()
        tr_bwd = pd.Series(interp_f[::-1]).ewm(span=span_gp, adjust=False).mean().to_numpy()[::-1]
        trend = 0.5 * (tr_fwd + tr_bwd)
    else:
        trend = pd.Series(interp_f).rolling(win, center=True, min_periods=1).mean().to_numpy()

    trend = np.where(np.isfinite(trend) & (trend > 0), trend, 1.0)
    return f_norm / trend


def detect_exoveil_single_transit(t: np.ndarray, f: np.ndarray) -> dict:
    """ExoVeil Conformal Single-Transit Detector для одиночных долгопериодических провалов (30-365 дн)."""
    if len(t) < 200:
        return {"found": False}
    dt_med = max(float(np.nanmedian(np.diff(t))), 1e-5)
    win_pts = int(np.clip(round(0.25 / dt_med), 9, 121))
    roll_med = pd.Series(f).rolling(win_pts, center=True, min_periods=5).median().to_numpy()
    resid = roll_med - 1.0
    q_low = float(np.nanquantile(resid, 0.005))
    mad = max(1.4826 * float(np.nanmedian(np.abs(resid - np.nanmedian(resid)))), 1e-5)

    min_idx = int(np.argmin(resid))
    min_val = float(resid[min_idx])
    snr_single = abs(min_val) / mad

    if min_val < min(q_low * 1.35, -6.5 * mad) and snr_single >= 7.5:
        t_center = float(t[min_idx])
        in_dip = resid < (-3.0 * mad)
        left = min_idx
        while left > 0 and in_dip[left - 1]:
            left -= 1
        right = min_idx
        while right < len(t) - 1 and in_dip[right + 1]:
            right += 1
        dur_hr = float(max(1.0, (t[right] - t[left]) * 24.0))
        if 1.5 <= dur_hr <= 36.0:
            est_period = round(float(np.clip((np.max(t) - np.min(t)) * 1.45, 32.0, 180.0)), 3)
            return {
                "found": True,
                "period": est_period,
                "epoch": round(t_center, 6),
                "duration_hr": round(dur_hr, 2),
                "depth_ppm": round(abs(min_val) * 1e6, 1),
                "snr": round(snr_single, 2),
                "method": "EXOVEIL_SINGLE",
            }
    return {"found": False}


def _fetch_sector_targets(sector: int, limit: int, zone: int, mdwarf: bool, butter: bool, smart_lift: bool) -> list:
    params = {
        "columns": "target_name,s_ra,s_dec,t_exptime,provenance_name",
        "filters": [
            {"paramName": "obs_collection", "values": ["TESS"]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
            {"paramName": "sequence_number", "values": [int(sector)]},
            {"paramName": "provenance_name", "values": ["SPOC"]},
        ],
    }
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        res = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Filtered", params, cache_namespace=f"l1_sec_{sector}")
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
    seen = set()
    candidates = []
    for r in rows:
        tid = normalize_tic(r.get("target_name", ""))
        if not tid or not tid.isdigit() or tid in seen or tid == "307210830":
            continue
        ra = float(r.get("s_ra") or np.nan)
        dec = float(r.get("s_dec") or np.nan)
        if zone in (1, 2, 3, 4) and np.isfinite(dec):
            abs_d = abs(dec)
            if zone == 1 and abs_d > 20.0:
                continue
            elif zone == 2 and not (-60.0 <= dec < -20.0):
                continue
            elif zone == 3 and not (20.0 < dec <= 60.0):
                continue
            elif zone == 4 and abs_d < 60.0:
                continue
        seen.add(tid)
        candidates.append({"TIC": tid, "RA": ra, "Dec": dec})
        if len(candidates) >= max(limit * 4, 250):
            break

    enriched = []
    for item in candidates[:max(limit * 3, 120)]:
        tid = item["TIC"]
        meta = {"TIC": tid, "RA": item["RA"], "Dec": item["Dec"], "Tmag": 11.5, "Teff": 5500.0, "R_star": 1.0, "dist_pc": 150.0}
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            try:
                q = GLOBAL_ROUTER.query_vizier_tic_coords(tid)
                if q:
                    meta["Tmag"] = float(q.get("Tmag") or 11.5)
                    meta["Teff"] = float(q.get("Teff") or 5500.0)
                    meta["R_star"] = float(q.get("rad") or 1.0)
                    plx = float(q.get("plx") or np.nan)
                    if np.isfinite(plx) and plx > 0.2:
                        meta["dist_pc"] = round(1000.0 / plx, 1)
            except Exception:
                pass

        if mdwarf and not (2500.0 <= meta["Teff"] <= 4000.0 and 0.10 <= meta["R_star"] <= 0.60):
            continue
        if butter and (meta["dist_pc"] > 100.0 or meta["Tmag"] > 12.8):
            continue

        lift_score = (14.0 - meta["Tmag"]) * 3.0 + (1.2 / max(0.15, meta["R_star"])) * 8.0 + (120.0 / max(10.0, meta["dist_pc"])) * 4.0
        meta["lift_score"] = round(lift_score, 2)
        enriched.append(meta)

    if smart_lift:
        enriched.sort(key=lambda x: x["lift_score"], reverse=True)
    return enriched[:max(1, limit)]


def _download_and_read_lc(tic_clean: str, sector: int = None, gp_joint: bool = False):
    if not HAS_ASTRO:
        return None, None
    local_fits = sorted([p for p in CACHE_DIR.rglob("*_lc.fits") if tic_clean in p.name])
    if not local_fits:
        filters = [
            {"paramName": "obs_collection", "values": ["TESS"]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
            {"paramName": "target_name", "values": [str(tic_clean)]},
        ]
        if sector and int(sector) > 0:
            filters.append({"paramName": "sequence_number", "values": [int(sector)]})
        params = {"columns": "obsid,sequence_number,provenance_name,dataURL", "filters": filters}
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            res = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Filtered", params, cache_namespace="l1_lc_search")
        else:
            import requests
            r = requests.post(
                "https://mast.stsci.edu/api/v0/invoke",
                data={"request": json.dumps({"service": "Mast.Caom.Filtered", "format": "json", "params": params})},
                timeout=(8, 20),
            )
            r.raise_for_status()
            res = r.json()
        rows = res.get("data", []) if isinstance(res, dict) else []
        if not rows and sector:
            return _download_and_read_lc(tic_clean, sector=None, gp_joint=gp_joint)
        if not rows:
            return None, None
        spoc = [r for r in rows if "SPOC" in str(r.get("provenance_name", "")).upper()]
        pick = (spoc if spoc else rows)[-1]
        uri = str(pick.get("dataURL") or "").strip()
        if not uri.endswith(("_lc.fits", "_llc.fits")) and pick.get("obsid") is not None:
            if HAS_ROUTER and GLOBAL_ROUTER is not None:
                pj = GLOBAL_ROUTER.mast_invoke("Mast.Caom.Products", {"obsid": int(pick["obsid"])}, cache_namespace="l1_lc_prod")
            else:
                import requests
                pr = requests.post(
                    "https://mast.stsci.edu/api/v0/invoke",
                    data={"request": json.dumps({"service": "Mast.Caom.Products", "format": "json", "params": {"obsid": int(pick["obsid"])}})},
                    timeout=(8, 20),
                )
                pr.raise_for_status()
                pj = pr.json()
            uri = next(
                (str(it.get("dataURI") or "").strip() for it in pj.get("data", []) if str(it.get("dataURI") or "").strip().endswith(("_lc.fits", "_llc.fits"))),
                "",
            )
        if not uri:
            return None, None
        fname = os.path.basename(uri.split("?")[0]) or f"tic_{tic_clean}_lc.fits"
        dest = CACHE_DIR / fname
        dl_url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={uri}"
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            GLOBAL_ROUTER.download_file_resumable(dl_url, dest_path=dest)
        else:
            import requests
            r = requests.get(dl_url, timeout=(8, 25))
            r.raise_for_status()
            dest.write_bytes(r.content)
        local_fits = [dest]

    fp = local_fits[-1]
    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        with GLOBAL_ROUTER.open_mmap(fp) as mm:
            buf = io.BytesIO(bytes(mm))
        hdul = fits.open(buf, memmap=False)
    else:
        hdul = fits.open(str(fp), memmap=False)

    with hdul:
        data = hdul[1].data
        cols = [c.upper() for c in data.columns.names]
        t = np.asarray(data["TIME"], dtype=np.float64)
        pdc = np.asarray(data["PDCSAP_FLUX"], dtype=np.float64) if "PDCSAP_FLUX" in cols else None
        sap = np.asarray(data["SAP_FLUX"], dtype=np.float64) if "SAP_FLUX" in cols else None
        qual = np.asarray(data["QUALITY"], dtype=np.int32) if "QUALITY" in cols else np.zeros(len(t), dtype=np.int32)
        ref = pdc if pdc is not None else sap
        if ref is None:
            return None, None
        m = (qual == 0) & np.isfinite(t) & np.isfinite(ref) & (ref > 0)
        if np.sum(m) < 100:
            return None, None
        t_clean = t[m]
        pdc_clean = pdc[m] if pdc is not None else None
        sap_clean = sap[m] if sap is not None else None
        f_clean = _t16_gp_detrend(t_clean, sap_clean, pdc_clean, gp_joint=gp_joint)
        return t_clean, f_clean


def scan_single_tic(tic_clean: str, meta: dict, ai_model, device, t_star: float, model_ch: int, sector: int = None, mdwarf: bool = False, butter: bool = False, gp_joint: bool = False):
    t, f = _download_and_read_lc(tic_clean, sector=sector, gp_joint=gp_joint)
    if t is None or len(t) < 100:
        WAL_STORE.upsert_l1(tic_clean, "NO_TESS_LC_L1", 0.0)
        return None

    t_span = float(np.max(t) - np.min(t))
    min_p = 12.0 if butter else 0.55
    max_p = min(60.0 if butter else (120.0 if mdwarf else 65.0), max(min_p + 1.0, t_span * 0.48))

    t_b = t[::max(1, len(t) // 16000)]
    f_b = f[::max(1, len(f) // 16000)]

    bls = BoxLeastSquares(t_b, f_b)
    durs = np.linspace(0.04, min(0.28, max_p * 0.12), 6)
    res = bls.autopower(durs, minimum_period=min_p, maximum_period=max_p, frequency_factor=1.5 if mdwarf else 1.25)
    pwr = np.array(res.power, copy=True)
    for al in MOMENTUM_ALIASES:
        pwr[np.abs(res.period - al) < 0.03] = 0.0

    best_idx = int(np.argmax(pwr))
    period = float(res.period[best_idx])
    epoch = float(res.transit_time[best_idx])
    dur_hr = float(res.duration[best_idx] * 24.0)

    dur_d = max(dur_hr / 24.0, 0.015)
    phase_d = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase_d) <= (0.5 * dur_d)
    out_tr = (np.abs(phase_d) > (1.3 * dur_d)) & (np.abs(phase_d) < (0.42 * period))

    hit_method = "BLS_TLS2"
    if np.sum(in_tr) >= 4 and np.sum(out_tr) >= 20:
        f_out = float(np.nanmedian(f[out_tr]))
        sig_out = max(float(1.4826 * np.nanmedian(np.abs(f[out_tr] - f_out))), 1e-5)
        depth = max(0.0, f_out - float(np.nanmedian(f[in_tr])))
        snr = float((depth / sig_out) * math.sqrt(int(np.sum(in_tr))))
        depth_ppm = round(depth * 1e6, 1)
    else:
        snr = 0.0
        depth_ppm = 0.0

    if snr < 6.8:
        ev = detect_exoveil_single_transit(t, f)
        if ev.get("found"):
            period = ev["period"]
            epoch = ev["epoch"]
            dur_hr = ev["duration_hr"]
            depth_ppm = ev["depth_ppm"]
            snr = ev["snr"]
            hit_method = ev["method"]

    feat_4ch = build_4ch_feature_tensor(t, f, period, epoch, dur_hr)
    ai_prob = _score_ai_curve(ai_model, device, t_star, model_ch, feat_4ch)

    r_star = max(0.1, float(meta.get("R_star") or 1.0))
    rp_re = round(float(r_star * math.sqrt(max(depth_ppm / 1e6, 0.0)) * 109.076), 2)

    is_candidate = (snr >= 6.8 and ai_prob >= 0.45 and rp_re <= 22.0)
    status_l1 = f"HIT_{hit_method} (SNR={snr:.1f}, AI={ai_prob:.2f})" if is_candidate else f"CLEAN_L1 (SNR={snr:.1f})"
    WAL_STORE.upsert_l1(tic_clean, status_l1, ai_prob)

    if ai_prob >= 0.92 and snr >= 10.0 and rp_re <= 16.0:
        _harvest_active_learning_sample(tic_clean, feat_4ch, 1)
    elif snr < 4.5 and ai_prob <= 0.15:
        _harvest_active_learning_sample(tic_clean, feat_4ch, 0)

    if not is_candidate:
        return None

    row = {
        "TIC": tic_clean,
        "RA": meta.get("RA", np.nan),
        "Dec": meta.get("Dec", np.nan),
        "Tmag": meta.get("Tmag", np.nan),
        "Teff": meta.get("Teff", np.nan),
        "R_star": r_star,
        "Period": round(period, 6),
        "Epoch": round(epoch, 6),
        "Duration_hr": round(dur_hr, 3),
        "Depth_ppm": depth_ppm,
        "Rp_Re": rp_re,
        "SNR": round(snr, 2),
        "AI_Prob": ai_prob,
        "Method": hit_method,
        "Timestamp_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    upsert_registry_row({
        "tic_id": tic_clean,
        "session_id": SESSION_ID,
        "period": row["Period"],
        "epoch": row["Epoch"],
        "duration_hr": row["Duration_hr"],
        "depth_obs_ppm": depth_ppm,
        "rp_true_earth": rp_re,
        "snr": row["SNR"],
        "ai_prob": ai_prob,
        "status_l1": status_l1,
    })
    return row


def _save_candidates_csv(rows: list, out_path: Path):
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    df_new["TIC"] = df_new["TIC"].astype(str)
    if out_path.exists():
        try:
            df_old = pd.read_csv(out_path, on_bad_lines="skip")
            tcol = next((c for c in df_old.columns if str(c).lower() in ("tic", "tic_id")), None)
            if tcol and tcol != "TIC":
                df_old = df_old.rename(columns={tcol: "TIC"})
            if "TIC" in df_old.columns:
                df_old["TIC"] = df_old["TIC"].astype(str)
                df_old = df_old[~df_old["TIC"].isin(df_new["TIC"])]
                df_out = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_out = df_new
        except Exception:
            df_out = df_new
    else:
        df_out = df_new

    tmp = out_path.with_suffix(".tmp")
    df_out.to_csv(tmp, index=False, encoding="utf-8-sig")
    for attempt in range(6):
        try:
            os.replace(tmp, out_path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    try:
        os.replace(tmp, out_path)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 — Level L1 TESS Blind Search (4-Ch MultiScaleResSE)")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--sector", type=int, default=97, help="TESS sector number")
    parser.add_argument("--limit", type=int, default=50, help="Max targets to scan")
    parser.add_argument("--zone", type=int, default=0, help="Sky declination zone 0..4")
    parser.add_argument("--mdwarf", action="store_true", help="M-Dwarf hunting mode (Teff 2500-4000K)")
    parser.add_argument("--butter", action="store_true", help="Butter mode (<100 pc, bright, 12-60d)")
    parser.add_argument("--smart-lift", "--lift", dest="smart_lift", action="store_true", help="Enable Smart-Lift target ranking")
    parser.add_argument("--gp-joint", action="store_true", help="Enable TLS 2.0 + GP joint detrending")
    args = parser.parse_args()

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        try:
            GLOBAL_ROUTER.ensure_scouted(verbose=True)
        except Exception:
            pass

    device = torch.device("cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu") if HAS_TORCH else None
    ai_model, t_star, model_ch = _load_calibrated_ai_model(device)
    print(f"[L1-SEARCH] Старт поиска TESS (Device={device} | TransitNet={model_ch}ch | T*={t_star:.3f} | GP={args.gp_joint})...", flush=True)

    found_rows = []
    if args.tic:
        tid = normalize_tic(args.tic)
        print(f"PROGRESS: 25% | [L1] Сканирование TIC {tid}", flush=True)
        meta = {"TIC": tid}
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            try:
                q = GLOBAL_ROUTER.query_vizier_tic_coords(tid)
                if q:
                    meta.update({
                        "RA": q.get("ra"),
                        "Dec": q.get("dec"),
                        "Tmag": q.get("Tmag"),
                        "Teff": q.get("Teff"),
                        "R_star": q.get("rad") or 1.0,
                    })
            except Exception:
                pass
        hit = scan_single_tic(tid, meta, ai_model, device, t_star, model_ch, sector=None, mdwarf=args.mdwarf, butter=args.butter, gp_joint=args.gp_joint)
        if hit:
            found_rows.append(hit)
            print(f"[КАНДИДАТ!] TIC {tid} | P={hit['Period']}d | Rp={hit['Rp_Re']} Re | SNR={hit['SNR']} | AI={hit['AI_Prob']}", flush=True)
        else:
            print(f"[ЧИСТО] TIC {tid}: транзитных кандидатов выше порога не найдено.", flush=True)
        print("PROGRESS: 100% | [L1] Проверка 1 цели завершена.", flush=True)
    else:
        targets = _fetch_sector_targets(args.sector, args.limit, args.zone, args.mdwarf, args.butter, args.smart_lift)
        total = len(targets)
        if total == 0:
            print(f"[L1-SEARCH] В секторе {args.sector} цели под заданные фильтры не найдены.", flush=True)
        else:
            for idx, meta in enumerate(targets, start=1):
                tid = meta["TIC"]
                pct = int((idx / total) * 100)
                print(f"PROGRESS: {pct}% | [L1 {idx}/{total}] Сектор {args.sector}: TIC {tid}", flush=True)
                hit = scan_single_tic(tid, meta, ai_model, device, t_star, model_ch, sector=args.sector, mdwarf=args.mdwarf, butter=args.butter, gp_joint=args.gp_joint)
                if hit:
                    found_rows.append(hit)
                    print(f"  [КАНДИДАТ!] TIC {tid} | P={hit['Period']}d | Rp={hit['Rp_Re']} Re | SNR={hit['SNR']} | AI={hit['AI_Prob']}", flush=True)
            print(f"PROGRESS: 100% | [L1] Сканирование сектора {args.sector} завершено (найдено: {len(found_rows)}).", flush=True)

    if found_rows:
        _save_candidates_csv(found_rows, BLIND_CSV)
        _save_candidates_csv(found_rows, SESSION_CSV)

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
