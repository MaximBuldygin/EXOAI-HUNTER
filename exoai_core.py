#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Core Failover Mirror Router & Unified Deduplicated Registry
Control Word: CLARET-41
"""

import os
import json
import time
import socket
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
REGISTRY_CSV = RESULTS_DIR / "verified_registry.csv"
FEEDBACK_DIR = RESULTS_DIR / "training_feedback"

SESSION_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

# Full mirror pools across all 17 astronomical archives & surveys
MIRROR_POOLS = {
    "vizier": [
        ("CfA-Harvard", "vizier.cfa.harvard.edu"),
        ("IDIA-SouthAfrica", "vizier.idia.ac.za"),
        ("NAOJ-Tokyo", "vizier.nao.ac.jp"),
        ("China-VO", "vizier.china-vo.org"),
        ("CDS-Strasbourg", "vizier.cds.unistra.fr"),
        ("IUCAA-Pune", "vizier.iucaa.in"),
        ("INASAN-Moscow", "vizier.inasan.ru"),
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
    "updated_utc",
    "ra",
    "dec",
    "tmag",
    "teff",
    "r_star",
    "period",
    "epoch",
    "duration_hr",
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
    "neb_risk",
    "centroid_status",
    "centroid_shift_px",
    "catalog_13_verdict",
    "gaia_dr4_status",
    "cheops_status",
    "plato_pic_status",
    "ngts_status",
    "nasa_tce_status",
    "deep_score",
    "final_verdict",
    "zip_pack_path",
]


class MirrorFailoverRouter:
    """
    Ping-sorted failover router with First-Success Short-Circuit and 10-minute quarantine.
    """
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
            active = []
            quarantined = []
            for name, ep in nodes:
                q_until = self._quarantine_until.get(name, 0.0)
                if now < q_until:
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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tic = normalize_tic(row_dict.get("tic_id", ""))
    if not tic:
        return
    df = load_registry()
    clean_row = {col: "" for col in REGISTRY_COLUMNS}
    if not df.empty and tic in set(df["tic_id"]):
        existing = df[df["tic_id"] == tic].iloc[-1].to_dict()
        for k, v in existing.items():
            if pd.notna(v) and str(v) != "":
                clean_row[k] = v

    for k, v in row_dict.items():
        if k in clean_row and v is not None and str(v) != "nan":
            clean_row[k] = v

    clean_row["tic_id"] = tic
    clean_row["session_id"] = row_dict.get("session_id") or SESSION_ID
    clean_row["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    if not df.empty:
        df = df[df["tic_id"] != tic]
    df = pd.concat([df, pd.DataFrame([clean_row])], ignore_index=True)
    df = df.drop_duplicates(subset=["tic_id"], keep="last")

    tmp_path = REGISTRY_CSV.with_suffix(".tmp.csv")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, REGISTRY_CSV)


def is_already_verified(tic_id: str, stage: str = "13cat") -> tuple:
    """
    Returns (should_skip: bool, cached_row: dict).
    Never skips if previous check ended with WARN: SERVER TIMEOUT.
    """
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
        if v13 and "CLEAN_PARTIAL" not in v13 and "ERR" not in v13:
            return True, row
    elif stage == "deep":
        ds = str(row.get("deep_score", ""))
        if ds != "" and ds != "nan" and verdict != "":
            return True, row
    elif stage == "centroid":
        cs = str(row.get("centroid_status", ""))
        if cs in ("ON-TARGET", "OFF-TARGET", "MARGINAL"):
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
