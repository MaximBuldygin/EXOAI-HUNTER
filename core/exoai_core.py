#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 — Unified Registry (L1 -> L6), Triage Elevator (3 Shields) & AI Feedback Harvester
Control Word: Операция Ы
"""

import os
import json
import time
import socket
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
if UNIFIED_RESULTS.exists() or os.path.exists("K:/"):
    RESULTS_DIR = UNIFIED_RESULTS
else:
    RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_CSV = RESULTS_DIR / "verified_registry.csv"
FEEDBACK_DIR = RESULTS_DIR / "training_feedback"
FEEDBACK_NPZ = FEEDBACK_DIR / "feedback_samples.npz"

SESSION_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

MIRROR_POOLS = {
    "vizier": [
        ("INASAN-Moscow", "vizier.inasan.ru"),
        ("CfA-Harvard", "vizier.cfa.harvard.edu"),
        ("IDIA-SouthAfrica", "vizier.idia.ac.za"),
        ("NAOJ-Tokyo", "vizier.nao.ac.jp"),
        ("China-VO", "vizier.china-vo.org"),
        ("CDS-Strasbourg", "vizier.cds.unistra.fr"),
        ("IUCAA-Pune", "vizier.iucaa.in"),
    ],
    "simbad": [
        ("SIMBAD-Harvard", "https://simbad.cfa.harvard.edu/simbad/sim-script"),
        ("SIMBAD-IDIA", "https://simbad.idia.ac.za/simbad/sim-script"),
        ("SIMBAD-CDS", "https://simbad.cds.unistra.fr/simbad/sim-script"),
    ],
    "gaia": [
        ("Gaia-AIP-Potsdam", "https://gaia.aip.de/tap/sync"),
        ("ESA-Gaia-ESAC", "https://gea.esac.esa.int/tap-server/tap/sync"),
        ("Flatiron-Gaia", "https://users.flatironinstitute.org/~gaia/"),
    ],
    "nasa_tap": [
        ("Caltech-ExoArchive", "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"),
        ("MAST-STScI", "https://mast.stsci.edu/api/v0.1/Download/file"),
    ],
    "cheops": [
        ("DACE-Geneva-CHEOPS", "https://dace.unige.ch/cheopsDatabase/"),
        ("SSDC-ASI-CHEOPS", "https://www.ssdc.asi.it/cheops/"),
        ("ESASky-TAP", "https://sky.esa.int/esasky-tap/tap/sync"),
    ],
    "plato": [
        ("ASI-SSDC-PLATO", "https://www.ssdc.asi.it/"),
        ("ESA-PLATO-Portal", "https://www.cosmos.esa.int/web/plato/plato-input-catalogue"),
    ],
    "ngts": [
        ("ESO-Science-TAP", "https://archive.eso.org/tap_cat/sync"),
        ("NGTS-Repository", "https://ngtransits.org/"),
    ],
}

REGISTRY_COLUMNS = [
    "tic_id",
    "session_id",
    "status_scope",
    "search_mode",
    "stage_level",
    "checks_passed",
    "gold_locked",
    "created_utc",
    "updated_utc",
    "ra",
    "dec",
    "tmag",
    "teff",
    "r_star",
    "period",
    "epoch",
    "duration_hr",
    "snr",
    "ai_prob",
    "depth_obs_ppm",
    "tic_contratio",
    "depth_true_ppm",
    "rp_earth",
    "rp_true_earth",
    "transit_shape",
    "t23_t14",
    "impact_b",
    "harmonic_check",
    "odd_even_sigma",
    "sec_eclipse_sigma",
    "heartbeat_flag",
    "ipd_multi_peak",
    "radio_lofar_vlass",
    "hz_teq_k",
    "neb_risk",
    "centroid_status",
    "centroid_shift_px",
    "catalog_13_verdict",
    "gaia_dr4_status",
    "cheops_status",
    "plato_pic_status",
    "ngts_status",
    "nasa_tce_status",
    "mcmc_rhat",
    "fpp_prob",
    "l6_speckle_status",
    "triage_priority",
    "deep_score",
    "final_verdict",
    "zip_pack_path",
]

MOMENTUM_ALIASES = (0.50, 1.00, 6.85, 13.70, 27.40)


class MirrorFailoverRouter:
    def __init__(self, quarantine_sec: int = 600):
        self.quarantine_sec = quarantine_sec
        self._quarantine_until = {}
        self._latency_ms = {}
        self._lock = threading.Lock()
        self._ranked = {k: list(v) for k, v in MIRROR_POOLS.items()}

    def _tcp_ping(self, target: str, timeout: float = 1.2) -> float:
        host = target
        port = 443
        if "://" in target:
            parsed = urlparse(target)
            host = parsed.hostname or target
            port = parsed.port or (80 if parsed.scheme == "http" else 443)
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return (time.perf_counter() - t0) * 1000.0
        except Exception:
            return 99999.0

    def benchmark_all(self, verbose: bool = True):
        summary = []
        for group, nodes in MIRROR_POOLS.items():
            scored = []
            for name, endpoint in nodes:
                ms = self._tcp_ping(endpoint, timeout=1.2)
                self._latency_ms[name] = ms
                if ms >= 90000.0:
                    self._quarantine_until[name] = time.time() + self.quarantine_sec
                scored.append((ms, name, endpoint))
            scored.sort(key=lambda x: x[0])
            self._ranked[group] = [(n, ep) for _, n, ep in scored]
            best_ms, best_name, _ = scored[0]
            if best_ms < 90000.0:
                summary.append(f"{group}:{best_name}({int(best_ms)}ms)")
            else:
                summary.append(f"{group}:OFFLINE")
        if verbose:
            print(f"[MIRROR-ROUTER] Ping leaders -> {' | '.join(summary)}", flush=True)

    def get_ordered_mirrors(self, group: str) -> list:
        now = time.time()
        with self._lock:
            nodes = self._ranked.get(group, [])
            active, quarantined = [], []
            for name, ep in nodes:
                if now < self._quarantine_until.get(name, 0.0):
                    quarantined.append((name, ep))
                else:
                    active.append((name, ep))
            return active if active else quarantined

    def mark_failed(self, name: str):
        with self._lock:
            self._quarantine_until[name] = time.time() + self.quarantine_sec

    def mark_success(self, group: str, name: str):
        with self._lock:
            self._quarantine_until.pop(name, None)
            nodes = self._ranked.get(group, [])
            for idx, (n, ep) in enumerate(nodes):
                if n == name and idx > 0:
                    nodes.pop(idx)
                    nodes.insert(0, (n, ep))
                    break


ROUTER = MirrorFailoverRouter()


def normalize_tic(raw_tic) -> str:
    return str(raw_tic).replace("TIC", "").replace(".0", "").strip()


def _to_float(val, default=0.0) -> float:
    try:
        if val is None or str(val).strip() in ("", "nan", "None", "NaN"):
            return default
        return float(val)
    except Exception:
        return default


def merge_checks_passed(old_str: str, new_tag: str) -> str:
    items = [x.strip() for x in str(old_str or "").split("|") if x.strip()]
    if not new_tag:
        return " | ".join(items)
    prefix = new_tag.split(":")[0].strip()
    filtered = [x for x in items if not x.startswith(prefix + ":") and x != prefix]
    filtered.append(new_tag.strip())
    return " | ".join(filtered)


def load_registry() -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not REGISTRY_CSV.exists():
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    try:
        df = pd.read_csv(REGISTRY_CSV, dtype={"tic_id": str}, on_bad_lines="skip")
        if "tic_id" in df.columns:
            df["tic_id"] = df["tic_id"].apply(normalize_tic)
            df = df.drop_duplicates(subset=["tic_id"], keep="last").reset_index(drop=True)
        for col in REGISTRY_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[REGISTRY_COLUMNS]
    except Exception:
        return pd.DataFrame(columns=REGISTRY_COLUMNS)


def upsert_registry_row(row_dict: dict):
    """
    Smart Passport Upsert (L1 -> L6) with GOLD ON-TARGET armor protection.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tic = normalize_tic(row_dict.get("tic_id", ""))
    if not tic:
        return
    df = load_registry()
    clean_row = {col: "" for col in REGISTRY_COLUMNS}
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    if not df.empty and tic in set(df["tic_id"]):
        existing = df[df["tic_id"] == tic].iloc[-1].to_dict()
        for k, v in existing.items():
            if pd.notna(v) and str(v) != "":
                clean_row[k] = v

    if not clean_row.get("created_utc"):
        clean_row["created_utc"] = now_str

    is_gold_locked = str(clean_row.get("gold_locked", "")).upper() in ("1", "TRUE", "YES", "LOCKED")
    old_score = _to_float(clean_row.get("deep_score"), 0.0)
    if old_score >= 75.0 and str(clean_row.get("centroid_status", "")) == "ON-TARGET":
        is_gold_locked = True
        clean_row["gold_locked"] = "LOCKED"

    protected_keys = {"period", "epoch", "duration_hr", "depth_obs_ppm", "rp_true_earth", "deep_score", "final_verdict", "centroid_status"}

    for k, v in row_dict.items():
        if k not in clean_row or v is None or str(v) in ("", "nan", "NaN"):
            continue
        if k == "checks_passed":
            clean_row["checks_passed"] = merge_checks_passed(clean_row.get("checks_passed", ""), str(v))
            continue
        if k == "search_mode" and clean_row.get("search_mode"):
            modes = set(str(clean_row["search_mode"]).split("+"))
            modes.add(str(v))
            clean_row["search_mode"] = "+".join(sorted(modes))
            continue
        if is_gold_locked and k in protected_keys:
            if k == "deep_score" and _to_float(v, 0.0) > old_score:
                clean_row[k] = v
            continue
        clean_row[k] = v

    if _to_float(clean_row.get("deep_score"), 0.0) >= 75.0 and str(clean_row.get("centroid_status", "")) == "ON-TARGET":
        clean_row["gold_locked"] = "LOCKED"

    clean_row["tic_id"] = tic
    clean_row["session_id"] = row_dict.get("session_id") or SESSION_ID
    clean_row["updated_utc"] = now_str

    if not df.empty:
        df = df[df["tic_id"] != tic]
    df = pd.concat([df, pd.DataFrame([clean_row])], ignore_index=True)
    df = df.drop_duplicates(subset=["tic_id"], keep="last")

    tmp_path = REGISTRY_CSV.with_suffix(".tmp.csv")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, REGISTRY_CSV)


def compute_triage_priority(row: dict) -> float:
    """
    Smart Elevator (Triage) score with 3 shields:
    1) Soft buffer for borderline 60-74
    2) Two-key Hard-Kill Veto on proven false positives / momentum aliases
    3) Aging bonus (+1 pt/day) so no target starves in queue
    """
    verdict = str(row.get("final_verdict", "")).upper()
    stage = str(row.get("stage_level", "")).upper()
    if "VETO" in verdict or "VETO" in stage or "OFF-TARGET" in str(row.get("centroid_status", "")).upper():
        return -999.0

    period = _to_float(row.get("period"), 0.0)
    for alias in MOMENTUM_ALIASES:
        if period > 0 and abs(period - alias) / alias < 0.012:
            return -500.0

    snr = _to_float(row.get("snr"), 8.0)
    ai_prob = _to_float(row.get("ai_prob"), 0.5)
    if ai_prob > 1.0:
        ai_prob /= 100.0
    score = _to_float(row.get("deep_score"), 0.0)
    rp = _to_float(row.get("rp_true_earth") or row.get("rp_earth"), 5.0)
    teff = _to_float(row.get("teff"), 5778.0)

    prio = min(snr, 60.0) * 0.7 + ai_prob * 35.0 + score * 0.45

    if 0.5 <= rp <= 4.5:
        prio += 14.0
    elif 4.5 < rp <= 14.0:
        prio += 7.0
    elif rp > 22.0:
        prio -= 25.0

    if 2400.0 <= teff <= 4000.0 or "M_DWARF" in str(row.get("search_mode", "")).upper():
        prio += 12.0

    if period >= 15.0:
        prio += 8.0

    created = str(row.get("created_utc", "")).strip()
    if created:
        try:
            dt = datetime.strptime(created[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            days_wait = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
            prio += min(20.0, days_wait * 1.0)
        except Exception:
            pass

    return round(prio, 2)


def triage_sort_queue(rows: list, wildcard_every: int = 5) -> list:
    scored = []
    for r in rows:
        p = compute_triage_priority(r)
        if p > -400.0:
            r_copy = dict(r)
            r_copy["triage_priority"] = p
            scored.append(r_copy)

    scored.sort(key=lambda x: x["triage_priority"], reverse=True)
    if len(scored) <= wildcard_every:
        return scored

    top_pool = []
    wildcard_pool = []
    for item in scored:
        sc = _to_float(item.get("deep_score"), 0.0)
        ai = _to_float(item.get("ai_prob"), 0.0)
        if (60.0 <= sc < 75.0) or (0.55 <= ai < 0.72):
            wildcard_pool.append(item)
        else:
            top_pool.append(item)

    merged = []
    t_idx, w_idx = 0, 0
    while t_idx < len(top_pool) or w_idx < len(wildcard_pool):
        for _ in range(wildcard_every - 1):
            if t_idx < len(top_pool):
                merged.append(top_pool[t_idx])
                t_idx += 1
        if w_idx < len(wildcard_pool):
            merged.append(wildcard_pool[w_idx])
            w_idx += 1
        elif t_idx < len(top_pool):
            merged.append(top_pool[t_idx])
            t_idx += 1
    return merged


def _to_1d_201(arr_item) -> np.ndarray:
    a = np.asarray(arr_item, dtype=np.float32)
    if a.ndim == 2:
        a = a[0]
    a = a.reshape(-1)
    if len(a) != 201:
        a = np.interp(np.linspace(0.0, 1.0, 201), np.linspace(0.0, 1.0, max(2, len(a))), a).astype(np.float32)
    std = float(np.nanstd(a))
    if std > 1e-8 and np.isfinite(std):
        a = (a - float(np.nanmedian(a))) / std
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def append_ai_feedback_sample(tensor_4ch: np.ndarray, label: int, tic_id: str = "", source_stage: str = "L3_L5", max_samples: int = 500):
    """
    Closed-loop AI Harvester (L1 <-> L5): унифицирован по 201-точечной сетке с deep_check.py и train_v5.py.
    """
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    vec = _to_1d_201(tensor_4ch)[np.newaxis, ...]
    lbl = np.asarray([int(label)], dtype=np.int64)
    meta = np.asarray([f"{normalize_tic(tic_id)}:{source_stage}"], dtype="<U48")

    try:
        if FEEDBACK_NPZ.exists():
            d = np.load(FEEDBACK_NPZ, allow_pickle=True)
            X_raw = d["X"] if "X" in d else d[d.files[0]]
            y_old = d["y"] if "y" in d else np.zeros(len(X_raw), dtype=np.int64)
            m_old = d["meta"] if "meta" in d else np.array([""] * len(X_raw), dtype="<U48")
            X_norm = np.stack([_to_1d_201(row) for row in X_raw], axis=0) if len(X_raw) > 0 else np.empty((0, 201), dtype=np.float32)
            X_new = np.concatenate([X_norm, vec], axis=0)[-max_samples:]
            y_new = np.concatenate([np.asarray(y_old, dtype=np.int64).reshape(-1), lbl], axis=0)[-max_samples:]
            m_new = np.concatenate([np.asarray(m_old, dtype="<U48").reshape(-1), meta], axis=0)[-max_samples:]
        else:
            X_new, y_new, m_new = vec, lbl, meta
        tmp_npz = FEEDBACK_DIR / "feedback_tmp.npz"
        np.savez_compressed(tmp_npz, X=X_new.astype(np.float32), y=y_new, meta=m_new)
        os.replace(tmp_npz, FEEDBACK_NPZ)
    except Exception:
        pass


def is_already_verified(tic_id: str, stage: str = "13cat") -> tuple:
    tic = normalize_tic(tic_id)
    df = load_registry()
    if df.empty or tic not in set(df["tic_id"]):
        return False, {}
    row = df[df["tic_id"] == tic].iloc[-1].to_dict()
    verdict = str(row.get("final_verdict", ""))
    if "TIMEOUT" in verdict or "ERR" in verdict:
        return False, row

    if stage == "13cat":
        v13 = str(row.get("catalog_13_verdict", ""))
        if v13 and "CLEAN_PARTIAL" not in v13 and "ERR" not in v13 and "NETWORK_RETRY" not in v13:
            return True, row
    elif stage == "deep":
        ds = str(row.get("deep_score", ""))
        if ds != "" and ds != "nan" and verdict not in ("", "PENDING", "CLEAN_NEW_CANDIDATE", "CLEAN_CANDIDATE"):
            return True, row
    elif stage == "centroid":
        cs = str(row.get("centroid_status", "")).upper()
        if cs in ("ON-TARGET", "OFF-TARGET", "OFF-TARGET_BLEND", "MARGINAL"):
            return True, row
    return False, row


def emit_progress(current: int, total: int, tic_id: str = "", label: str = ""):
    total = max(1, int(total))
    current = min(max(0, int(current)), total)
    pct = int(round(100.0 * current / total))
    suffix = f" | TIC {tic_id}" if tic_id else ""
    if label:
        suffix += f" ({label})"
    print(f"[PROGRESS {current}/{total} | {pct}%]{suffix}", flush=True)
