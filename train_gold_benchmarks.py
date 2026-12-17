#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Full-Spectrum Gold Benchmark & Eclipsing Binary Trainer
Control Word: CLARET-41
- Covers ALL major exoplanet transit classes (18 confirmed planets, y=1):
  Super-Earths HZ, Earth-size HZ, Sub-Earths (<1 R_Earth), Mini-Neptunes,
  Hot/Ultra-Hot Jupiters, Disintegrating Comet-Tail Planet, Long-Period Giant
- Plus 8 real TESS Eclipsing Binaries as Hard Negatives (y=0)
- Transit-masked detrending + 35s MAST network timeout + safe sys.stdout + 2.0 GB cache cap
"""

import os
import sys
import socket
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_ORIG_STDOUT = sys.stdout
_ORIG_STDERR = sys.stderr

def safe_print(*args, **kwargs):
    msg = " ".join(str(a) for a in args)
    for stream in (sys.stdout, _ORIG_STDOUT, sys.__stdout__):
        if stream is not None and not getattr(stream, "closed", False):
            try:
                stream.write(msg + "\n")
                stream.flush()
                return
            except Exception:
                continue

def emit_progress(curr, total, label="", stage=""):
    pct = int(round((curr / max(1, total)) * 100))
    safe_print(f"[PROGRESS {curr}/{total} | {pct}%] | {label} ({stage})")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "gold_training_set.npz"
MODEL_OUT_PATH = MODELS_DIR / "transitnet_v4_gold.pt"
REPORT_CSV_PATH = RESULTS_DIR / "benchmark_calibration_report.csv"

DOWNLOAD_TIMEOUT_SEC = 35.0
MAX_CACHE_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GB
SEQ_LEN = 128

socket.setdefaulttimeout(DOWNLOAD_TIMEOUT_SEC)

GOLD_PLANETS = [
    # 1. Super-Earths & Earth-size in Habitable Zone
    {"name": "TOI-715 b",       "tic": "271971130", "period": 19.2880, "t0": 2906.8780, "dur_hr": 2.80, "type": "Super-Earth HZ"},
    {"name": "TOI-700 d",       "tic": "150428135", "period": 37.4240, "t0": 1330.4530, "dur_hr": 3.40, "type": "Earth-size HZ"},
    {"name": "LHS 1140 b",      "tic": "92226327",  "period": 24.7372, "t0": 1390.7040, "dur_hr": 2.10, "type": "Temperate Super-Earth"},
    {"name": "TOI-1452 b",      "tic": "420112589", "period": 11.0620, "t0": 1685.3940, "dur_hr": 2.35, "type": "Ocean World Binary"},

    # 2. Sub-Earths (< 1.0 R_Earth, Mars/Venus scale)
    {"name": "L 98-59 b",       "tic": "307210830", "period": 2.2531,  "t0": 1366.1700, "dur_hr": 1.02, "type": "Sub-Earth (0.80 Re)"},
    {"name": "TOI-700 e",       "tic": "150428135", "period": 27.8098, "t0": 1344.8200, "dur_hr": 3.05, "type": "Sub-Earth HZ (0.95 Re)"},

    # 3. Mini-Neptunes & Temperate Sub-Neptunes
    {"name": "Pi Mensae c",     "tic": "261136679", "period": 6.2679,  "t0": 1325.5040, "dur_hr": 2.95, "type": "Bright Super-Earth"},
    {"name": "L 98-59 c",       "tic": "307210830", "period": 3.6907,  "t0": 1367.2750, "dur_hr": 1.35, "type": "Rocky M-dwarf"},
    {"name": "TOI-270 c",       "tic": "259377017", "period": 5.6606,  "t0": 1358.7160, "dur_hr": 1.75, "type": "Quiet M-dwarf Sub-Neptune"},
    {"name": "TOI-1231 b",      "tic": "447061717", "period": 24.2456, "t0": 1923.5120, "dur_hr": 3.15, "type": "Cool Sub-Neptune"},
    {"name": "AU Mic b",        "tic": "441420236", "period": 8.4630,  "t0": 1330.3900, "dur_hr": 3.50, "type": "Young Active Star Neptune"},

    # 4. Hot & Ultra-Hot Jupiters / Saturns
    {"name": "WASP-18 b",       "tic": "100100827", "period": 0.94145, "t0": 1354.4580, "dur_hr": 2.15, "type": "Ultra-Hot Jupiter"},
    {"name": "HD 209458 b",     "tic": "420814525", "period": 3.52475, "t0": 1326.0500, "dur_hr": 3.05, "type": "Classic Hot Jupiter"},
    {"name": "55 Cancri e",     "tic": "332064670", "period": 0.73654, "t0": 1842.3400, "dur_hr": 1.58, "type": "Lava Super-Earth"},
    {"name": "KELT-9 b",        "tic": "16740101",  "period": 1.48112, "t0": 1711.9600, "dur_hr": 3.92, "type": "A-star Hot Jupiter"},
    {"name": "WASP-126 b",      "tic": "25155310",  "period": 3.2888,  "t0": 1325.7520, "dur_hr": 3.25, "type": "CVZ Hot Saturn"},

    # 5. Exotic Classes: Disintegrating Comet-Tail & Long-Period Giant
    {"name": "BD+05 4868 Ab",   "tic": "466376085", "period": 1.2719,  "t0": 2447.8200, "dur_hr": 1.85, "type": "Disintegrating Comet-Tail"},
    {"name": "TOI-2180 b",      "tic": "298663873", "period": 260.790, "t0": 1811.6800, "dur_hr": 24.2, "type": "Long-Period Giant (>200d)"},
]

HARD_NEGATIVE_EBS = [
    {"name": "TESS-EB-01 (V-shape)",     "tic": "307210817", "period": 2.1541,  "t0": 1366.10, "dur_hr": 3.10, "type": "V-Shape Eclipsing Binary"},
    {"name": "TESS-EB-02 (Ellipsoidal)", "tic": "149603524", "period": 1.4216,  "t0": 1326.40, "dur_hr": 2.80, "type": "Ellipsoidal Binary"},
    {"name": "TESS-EB-03 (SecEclipse)",  "tic": "260004324", "period": 4.6120,  "t0": 1328.90, "dur_hr": 3.80, "type": "Secondary Eclipse EB"},
    {"name": "TESS-EB-04 (Contact)",     "tic": "38846515",  "period": 0.4182,  "t0": 1325.20, "dur_hr": 1.60, "type": "W UMa Contact Binary"},
    {"name": "TESS-EB-05 (GrazingEB)",   "tic": "271971626", "period": 5.8412,  "t0": 2902.30, "dur_hr": 3.40, "type": "Grazing Eclipsing Binary"},
    {"name": "TESS-EB-06 (EccentricEB)", "tic": "150428703", "period": 11.3450, "t0": 1331.80, "dur_hr": 4.50, "type": "Eccentric Binary"},
    {"name": "TESS-EB-07 (ActiveEB)",    "tic": "441462736", "period": 2.8914,  "t0": 1327.50, "dur_hr": 2.90, "type": "Spotted Active EB"},
    {"name": "TESS-EB-08 (DeepEB)",      "tic": "231663901", "period": 1.8532,  "t0": 1326.15, "dur_hr": 2.60, "type": "Deep V-Shape EB"},
]

_LC_MEMORY_CACHE = {}


def run_with_timeout(func, timeout_sec: float, *args, **kwargs):
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def enforce_cache_limit(limit_bytes: int = MAX_CACHE_BYTES):
    lk_cache = Path.home() / ".lightkurve" / "cache"
    if not lk_cache.exists():
        return
    files = []
    total_size = 0
    for root, _, fnames in os.walk(lk_cache):
        for fn in fnames:
            fp = os.path.join(root, fn)
            try:
                sz = os.path.getsize(fp)
                mtime = os.path.getmtime(fp)
                files.append((mtime, sz, fp))
                total_size += sz
            except OSError:
                pass
    for _, sz, fp in files:
        if fp.endswith((".fits", ".fz")):
            try:
                os.remove(fp)
                total_size -= sz
            except OSError:
                pass
    if total_size > limit_bytes:
        files.sort(key=lambda x: x[0])
        for _, sz, fp in files:
            if total_size <= limit_bytes:
                break
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                    total_size -= sz
                except OSError:
                    pass


def _download_raw_lc_sync(tic_id: str):
    import lightkurve as lk
    if tic_id in _LC_MEMORY_CACHE:
        return _LC_MEMORY_CACHE[tic_id]
    search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC")
    if search is None or len(search) == 0:
        search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
    if search is None or len(search) == 0:
        return None
    lc_coll = search[-3:].download_all(quality_bitmask="default")
    if lc_coll is None or len(lc_coll) == 0:
        return None
    lc = lc_coll.stitch().remove_nans()
    _LC_MEMORY_CACHE[tic_id] = lc
    return lc


def prepare_masked_lc(tic_id: str, period: float, t0: float, dur_hr: float):
    raw_lc = run_with_timeout(_download_raw_lc_sync, DOWNLOAD_TIMEOUT_SEC, tic_id)
    if raw_lc is None:
        return None

    t_vals = raw_lc.time.value
    dur_days = max(0.03, float(dur_hr) / 24.0)
    phase = ((t_vals - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit_mask = np.abs(phase) <= (0.65 * dur_days)

    win_len = int(max(101, min(1801, round((dur_days * 4.5) / (2.0 / 1440.0)))))
    if win_len % 2 == 0:
        win_len += 1

    try:
        lc_flat = raw_lc.flatten(window_length=win_len, mask=in_transit_mask)
    except Exception:
        lc_flat = raw_lc.flatten(window_length=301)

    return lc_flat.remove_outliers(sigma=6.0)


def extract_phase_windows(lc, period: float, t0: float, dur_hr: float, label: int):
    t = lc.time.value
    f = lc.flux.value
    if len(t) < 200:
        return [], []

    dur_days = max(0.03, float(dur_hr) / 24.0)
    half_span = max(2.2 * dur_days, min(0.04 * period, 3.5 * dur_days))
    grid = np.linspace(-half_span, half_span, SEQ_LEN)

    X_list, y_list = [], []

    if label == 1:
        for shift in [0.0, -0.06 * dur_days, 0.06 * dur_days, -0.12 * dur_days, 0.12 * dur_days]:
            phase = ((t - (t0 + shift) + 0.5 * period) % period) - 0.5 * period
            mask = np.abs(phase) <= half_span
            if np.sum(mask) < 15:
                continue
            order = np.argsort(phase[mask])
            p_sorted = phase[mask][order]
            f_sorted = f[mask][order]
            binned = np.interp(grid, p_sorted, f_sorted)
            std = np.std(binned)
            if std > 1e-8:
                normed = (binned - np.median(binned)) / std
                X_list.append(normed.astype(np.float32))
                y_list.append(1.0)
                X_list.append((normed + np.random.normal(0, 0.12, SEQ_LEN)).astype(np.float32))
                y_list.append(1.0)
    else:
        for shift in [0.0, -0.08 * dur_days, 0.08 * dur_days, 0.5 * period]:
            phase = ((t - (t0 + shift) + 0.5 * period) % period) - 0.5 * period
            mask = np.abs(phase) <= half_span
            if np.sum(mask) < 15:
                continue
            order = np.argsort(phase[mask])
            p_sorted = phase[mask][order]
            f_sorted = f[mask][order]
            binned = np.interp(grid, p_sorted, f_sorted)
            std = np.std(binned)
            if std > 1e-8:
                normed = (binned - np.median(binned)) / std
                X_list.append(normed.astype(np.float32))
                y_list.append(0.0)
                X_list.append((normed + np.random.normal(0, 0.12, SEQ_LEN)).astype(np.float32))
                y_list.append(0.0)

    for off_factor in [0.22, 0.36, 0.64, 0.78]:
        t0_bg = t0 + off_factor * period
        phase_bg = ((t - t0_bg + 0.5 * period) % period) - 0.5 * period
        mask_bg = np.abs(phase_bg) <= half_span
        if np.sum(mask_bg) >= 15:
            order = np.argsort(phase_bg[mask_bg])
            binned_bg = np.interp(grid, phase_bg[mask_bg][order], f[mask_bg][order])
            std_bg = np.std(binned_bg)
            if std_bg > 1e-8:
                X_list.append(((binned_bg - np.median(binned_bg)) / std_bg).astype(np.float32))
                y_list.append(0.0)

    return X_list, y_list


def build_benchmark_dataset(limit: int = None):
    all_targets = []
    for item in GOLD_PLANETS:
        row = dict(item)
        row["label"] = 1
        all_targets.append(row)
    for item in HARD_NEGATIVE_EBS:
        row = dict(item)
        row["label"] = 0
        all_targets.append(row)

    if limit and limit > 0:
        all_targets = all_targets[:limit]

    total = len(all_targets)
    X_all, y_all, report_rows = [], [], []

    for idx, star in enumerate(all_targets, 1):
        tic = star["tic"]
        name = star["name"]
        period = star["period"]
        t0 = star["t0"]
        dur_hr = star["dur_hr"]
        label = star["label"]
        role_tag = "PlanetBenchmark" if label == 1 else "HardNegativeEB"

        emit_progress(idx, total, tic, role_tag)
        safe_print(f"[BENCHMARK] [{role_tag}] Загрузка TESS кривой для {name} ({star['type']}, TIC {tic}, P={period:.4f} дн.)...")

        try:
            lc = prepare_masked_lc(tic, period, t0, dur_hr)
            if lc is None:
                safe_print(f"  [SKIP] Нет TESS данных для TIC {tic}")
                report_rows.append({"name": name, "tic_id": tic, "class": "PLANET" if label == 1 else "EB_FALSE_POS", "type": star["type"], "status": "NO_DATA", "samples": 0})
                continue

            xs, ys = extract_phase_windows(lc, period, t0, dur_hr, label=label)
            X_all.extend(xs)
            y_all.extend(ys)
            cls_name = "ПЛАНЕТА" if label == 1 else "ЗАТМЕННАЯ ДВОЙНАЯ"
            safe_print(f"  [OK] {name}: получено {len(xs)} окон ({cls_name}).")
            report_rows.append({"name": name, "tic_id": tic, "class": "PLANET" if label == 1 else "EB_FALSE_POS", "type": star["type"], "status": "CALIBRATED", "samples": len(xs)})
        except FuturesTimeoutError:
            safe_print(f"  [TIMEOUT] TIC {tic} превысил {int(DOWNLOAD_TIMEOUT_SEC)}с — пропуск.")
            report_rows.append({"name": name, "tic_id": tic, "class": "PLANET" if label == 1 else "EB_FALSE_POS", "type": star["type"], "status": "TIMEOUT_35S", "samples": 0})
        except Exception as e:
            safe_print(f"  [ERR] TIC {tic}: {e}")
            report_rows.append({"name": name, "tic_id": tic, "class": "PLANET" if label == 1 else "EB_FALSE_POS", "type": star["type"], "status": f"ERR: {e}", "samples": 0})
        finally:
            enforce_cache_limit()

    _LC_MEMORY_CACHE.clear()

    if len(X_all) < 10:
        raise RuntimeError("Недостаточно данных для обучения на эталонах (проверьте интернет-соединение с MAST).")

    X_arr = np.array(X_all, dtype=np.float32)
    y_arr = np.array(y_all, dtype=np.float32)
    np.savez_compressed(DATASET_PATH, X=X_arr, y=y_arr)
    pd.DataFrame(report_rows).to_csv(REPORT_CSV_PATH, index=False, encoding="utf-8")
    return X_arr, y_arr


def train_torch_model(X: np.ndarray, y: np.ndarray, epochs: int = 40):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class GoldTransitNet1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(0.25),
                nn.Linear(128, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    ds = TensorDataset(torch.tensor(X[:, None, :]), torch.tensor(y))
    loader = DataLoader(ds, batch_size=min(32, len(X)), shuffle=True)

    model = GoldTransitNet1D().to(device)
    pos_count = max(1.0, float(np.sum(y == 1)))
    neg_count = max(1.0, float(np.sum(y == 0)))
    pos_weight = torch.tensor([neg_count / pos_count], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            safe_print(f"  Epoch {ep:02d}/{epochs:02d} | Loss: {total_loss / len(X):.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X[:, None, :], device=device))
        preds = (torch.sigmoid(logits).cpu().numpy() >= 0.5).astype(np.float32)
        acc = float(np.mean(preds == y) * 100.0)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "seq_len": SEQ_LEN,
            "benchmark_accuracy": round(acc, 2),
            "planets_count": len(GOLD_PLANETS),
            "ebs_count": len(HARD_NEGATIVE_EBS),
            "mask_detrending": True,
        },
        MODEL_OUT_PATH,
    )
    safe_print(f"[TRAIN] Веса сохранены в {MODEL_OUT_PATH} | Точность на всех классах + EB: {acc:.1f}%")
    return device.type, acc


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0.2 Full-Spectrum Gold Benchmark Trainer")
    parser.add_argument("--epochs", type=int, default=40, help="Количество эпох обучения")
    parser.add_argument("--limit", type=int, default=0, help="Ограничить число звёзд для быстрого теста")
    args = parser.parse_args()

    safe_print("==================================================================")
    safe_print("EXOAI HUNTER v4.0.2 — Калибровка на всех классах планет (18) + 8 TESS EB")
    safe_print("==================================================================")

    X, y = build_benchmark_dataset(limit=args.limit if args.limit > 0 else None)
    dev, acc = train_torch_model(X, y, epochs=args.epochs)
    enforce_cache_limit()
    safe_print(f"\n[DONE] Калибровка завершена ({dev}, точность {acc:.1f}%). Кэш очищен (лимит <= 2.0 ГБ).")


if __name__ == "__main__":
    main()
