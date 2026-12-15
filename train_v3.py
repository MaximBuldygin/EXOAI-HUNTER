import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import logging
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FITS_CACHE_DIR = os.path.join(BASE_DIR, "fits_cache")
NPZ_CACHE_DIR = os.path.join(BASE_DIR, "npz_cache")
SECTOR_CACHE_DIR = os.path.join(BASE_DIR, "sector_cache")
DATASET_PATH = os.path.join(BASE_DIR, "dataset_v3.npz")
MODEL_V3_PATH = os.path.join(BASE_DIR, "transit_model_v3.pth")
MODEL_V2_PATH = os.path.join(BASE_DIR, "transit_model_v2.pth")

for d in (FITS_CACHE_DIR, NPZ_CACHE_DIR):
    os.makedirs(d, exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EXOAI-Hunter/3.0",
    "Accept": "text/csv,text/plain,*/*",
}


class TransitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def fetch_exofop_targets(limit_planets=130, limit_fp_eb=140):
    planets = []
    fps = []
    try:
        exofop_url = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
        resp = requests.get(exofop_url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        disp_col = "TFOPWG Disposition" if "TFOPWG Disposition" in df.columns else None
        df = df.dropna(subset=["TIC ID", "Period (days)", "Epoch (BJD)", "Duration (hours)"])
        df = df[(df["Period (days)"] > 0.5) & (df["Period (days)"] < 60.0)]

        if disp_col:
            df_pl = df[df[disp_col].isin(["KP", "CP"])].drop_duplicates(subset=["TIC ID"]).head(limit_planets)
            for _, r in df_pl.iterrows():
                ep = float(r["Epoch (BJD)"])
                if ep > 2457000.0:
                    ep -= 2457000.0
                planets.append({
                    "tic": str(int(r["TIC ID"])),
                    "period": float(r["Period (days)"]),
                    "epoch": ep,
                    "dur_h": float(r["Duration (hours)"]),
                    "label": 1.0,
                })

            df_fp = df[df[disp_col].isin(["FP", "FA"])].drop_duplicates(subset=["TIC ID"]).head(limit_fp_eb)
            for _, r in df_fp.iterrows():
                ep = float(r["Epoch (BJD)"])
                if ep > 2457000.0:
                    ep -= 2457000.0
                fps.append({
                    "tic": str(int(r["TIC ID"])),
                    "period": float(r["Period (days)"]),
                    "epoch": ep,
                    "dur_h": float(r["Duration (hours)"]),
                    "label": 0.0,
                })
    except Exception as e:
        print(f"   [Info] ExoFOP не ответил за 60с ({e}), переключаюсь на локальный автономный генератор...", flush=True)

    return planets, fps


def collect_local_star_curves(max_stars=160):
    curves = []
    seen = set()

    # 1. Сначала берём быстрые готовые кривые из npz_cache
    if os.path.exists(NPZ_CACHE_DIR):
        for fn in os.listdir(NPZ_CACHE_DIR):
            if fn.endswith(".npz"):
                tid = re.sub(r"[^0-9]", "", fn)
                if not tid or tid in seen:
                    continue
                try:
                    with np.load(os.path.join(NPZ_CACHE_DIR, fn), allow_pickle=False) as d:
                        t, f = d["t"], d["f"]
                        if len(t) >= 400:
                            curves.append((tid, t, f))
                            seen.add(tid)
                except Exception:
                    pass
            if len(curves) >= max_stars:
                return curves

    # 2. Добираем локальные FITS-файлы из fits_cache без выхода в интернет
    if os.path.exists(FITS_CACHE_DIR):
        import lightkurve as lk
        for root, _, files in os.walk(FITS_CACHE_DIR):
            for fn in files:
                if fn.endswith("_lc.fits"):
                    m = re.search(r"-(\d{16})-", fn)
                    tid = str(int(m.group(1))) if m else fn
                    if tid in seen:
                        continue
                    try:
                        lc = lk.read(os.path.join(root, fn)).remove_nans()
                        t = np.asarray(lc.time.value, dtype=np.float64)
                        f = np.asarray(lc.flux.value, dtype=np.float64)
                        med = np.nanmedian(f)
                        if np.isfinite(med) and med > 0 and len(t) >= 400:
                            curves.append((tid, t, f / med))
                            seen.add(tid)
                    except Exception:
                        pass
                if len(curves) >= max_stars:
                    return curves

    return curves


def build_offline_realistic_dataset(max_stars=150):
    print("[Offline] Сбор реальных кривых блеска TESS из локального кэша (fits_cache + npz_cache)...", flush=True)
    curves = collect_local_star_curves(max_stars=max_stars)
    print(f"   -> Найдено локальных звёзд с реальным шумом TESS: {len(curves)}", flush=True)
    if len(curves) < 10:
        return None, None, None

    rng = np.random.default_rng(12345)
    X_list, y_list, g_list = [], [], []

    for tid, t, f in curves:
        s = pd.Series(f)
        trend = s.rolling(window=101, center=True, min_periods=1).median().values
        trend = np.where(trend == 0, 1.0, trend)
        det_base = (f / trend) - 1.0

        # На каждую реальную звезду генерируем по 4 варианта (2 планетных U-транзита и 2 ложных V/EB/шум),
        # строго привязывая все окна этой звезды к одному ID группы (tid)
        for sample_idx in range(4):
            is_planet = (sample_idx < 2)
            per = float(rng.uniform(1.2, 18.0))
            epoch = float(t[0] + rng.uniform(0.0, per))
            dur_h = float(rng.uniform(1.5, 6.5))
            dur_d = dur_h / 24.0
            half_dur_ph = (dur_d / per) * 0.5

            phase = ((t - epoch + 0.5 * per) % per) / per - 0.5
            det = det_base.copy()

            if is_planet:
                # Реалистичный U-образный планетный транзит с потемнением к краю
                depth = float(rng.uniform(0.0006, 0.008))
                in_tr = np.abs(phase) <= half_dur_ph
                if np.any(in_tr):
                    u = np.abs(phase[in_tr]) / max(half_dur_ph, 1e-6)
                    profile = np.sqrt(np.clip(1.0 - u ** 2, 0.0, 1.0))
                    det[in_tr] -= depth * (0.25 + 0.75 * profile)
                lbl = 1.0
            else:
                mode = int(rng.integers(0, 3))
                if mode == 0:
                    # V-образная затменная двойная + вторичное затмение на фазе 0.5
                    depth = float(rng.uniform(0.003, 0.035))
                    in_tr = np.abs(phase) <= half_dur_ph
                    if np.any(in_tr):
                        u = np.abs(phase[in_tr]) / max(half_dur_ph, 1e-6)
                        det[in_tr] -= depth * (1.0 - u)
                    sec_ph = ((t - (epoch + 0.5 * per) + 0.5 * per) % per) / per - 0.5
                    in_sec = np.abs(sec_ph) <= half_dur_ph * 0.8
                    if np.any(in_sec):
                        u2 = np.abs(sec_ph[in_sec]) / max(half_dur_ph * 0.8, 1e-6)
                        det[in_sec] -= depth * float(rng.uniform(0.2, 0.6)) * (1.0 - u2)
                elif mode == 1:
                    # Звёздная активность / синусоидальная переменность (rotational modulation)
                    amp = float(rng.uniform(0.001, 0.01))
                    det += amp * np.sin(2.0 * np.pi * phase * float(rng.choice([1.0, 2.0])))
                # mode == 2: чистый инструментальный шум / выброс
                lbl = 0.0

            half_win = min(0.5, (dur_d / per) * 4.0)
            mask = np.abs(phase) <= half_win
            if np.sum(mask) < 30:
                mask = np.abs(phase) <= 0.15
            if np.sum(mask) < 20:
                continue

            bins = np.linspace(-half_win, half_win, 202)
            dig = np.digitize(phase[mask], bins)
            w = np.array([
                np.median(det[mask][dig == i]) if np.any(dig == i) else 0.0
                for i in range(1, 202)
            ], dtype=np.float32)
            std = np.std(w)
            if std > 0:
                w = (w - np.median(w)) / std
                X_list.append(w)
                y_list.append(lbl)
                g_list.append(tid)

                X_list.append(w[::-1].copy())
                y_list.append(lbl)
                g_list.append(tid)

    if len(X_list) < 50:
        return None, None, None

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    groups = np.array(g_list, dtype=str)
    np.savez_compressed(DATASET_PATH, X=X, y=y, groups=groups)
    print(f"   -> Автономный датасет сохранён в {DATASET_PATH} (окон: {len(X)}, уникальных звёзд: {len(set(g_list))})", flush=True)
    return X, y, groups


def load_star_lc(tic_id):
    npz_path = os.path.join(NPZ_CACHE_DIR, f"TIC_{tic_id}.npz")
    if os.path.exists(npz_path):
        try:
            with np.load(npz_path, allow_pickle=False) as d:
                if len(d["t"]) >= 100:
                    return d["t"], d["f"]
        except Exception:
            pass

    import lightkurve as lk
    try:
        search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC")
        if search is None or len(search) == 0:
            return None, None
        times, fluxes = [], []
        for item in search[-3:]:
            lc = item.download(download_dir=FITS_CACHE_DIR)
            if lc is not None:
                lc = lc.remove_nans()
                t = np.asarray(lc.time.value, dtype=np.float64)
                f = np.asarray(lc.flux.value, dtype=np.float64)
                med = np.nanmedian(f)
                if np.isfinite(med) and med > 0 and len(t) > 100:
                    times.append(t)
                    fluxes.append(f / med)
        if not times:
            return None, None
        t_all = np.concatenate(times)
        f_all = np.concatenate(fluxes)
        order = np.argsort(t_all)
        return t_all[order], f_all[order]
    except Exception:
        return None, None


def extract_windows_for_star(rec):
    tic = rec["tic"]
    t, f = load_star_lc(tic)
    if t is None or len(t) < 200:
        return [], [], None

    s = pd.Series(f)
    trend = s.rolling(window=101, center=True, min_periods=1).median().values
    trend = np.where(trend == 0, 1.0, trend)
    det = (f / trend) - 1.0

    period = rec["period"]
    epoch = rec["epoch"]
    dur_h = rec["dur_h"]
    label = rec["label"]

    phase = ((t - epoch + 0.5 * period) % period) / period - 0.5
    dur_phase = max(0.01, (dur_h / 24.0) / period)
    half_win = min(0.5, dur_phase * 4.0)

    windows = []
    for shift in (-0.004, 0.0, 0.004):
        ph_s = phase + shift
        mask = np.abs(ph_s) <= half_win
        if np.sum(mask) < 30:
            mask = np.abs(ph_s) <= 0.15
        if np.sum(mask) < 20:
            continue
        bins = np.linspace(-half_win, half_win, 202)
        dig = np.digitize(ph_s[mask], bins)
        w = np.array([
            np.median(det[mask][dig == i]) if np.any(dig == i) else 0.0
            for i in range(1, 202)
        ], dtype=np.float32)
        std = np.std(w)
        if std > 0:
            w = (w - np.median(w)) / std
            windows.append(w)
            windows.append(w[::-1].copy())

    labels = [label] * len(windows)
    return windows, labels, tic


def build_clean_dataset(n_planets=130, n_ebs=140, workers=6):
    print("[1/4] Загрузка списков подтверждённых планет (ExoFOP KP/CP) и ложных срабатываний (FP)...", flush=True)
    planets, exofop_fps = fetch_exofop_targets(limit_planets=n_planets, limit_fp_eb=n_ebs)
    print(f"   -> Получено из сети: {len(planets)} планет и {len(exofop_fps)} ложных срабатываний.", flush=True)

    if len(planets) < 10 or len(exofop_fps) < 10:
        return build_offline_realistic_dataset(max_stars=150)

    all_recs = planets + exofop_fps
    print(f"[2/4] Скачивание кривых и построение чистых окон ({workers} потоков)...", flush=True)
    X_list, y_list, g_list = [], [], []
    done = 0
    total = len(all_recs)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(extract_windows_for_star, r) for r in all_recs]
        for fut in as_completed(futs):
            done += 1
            wins, lbls, tic = fut.result()
            if wins:
                X_list.extend(wins)
                y_list.extend(lbls)
                g_list.extend([tic] * len(wins))
            if done % 20 == 0 or done == total:
                print(f"   -> Обработано звёзд: {done}/{total} | Собрано окон: {len(X_list)}", flush=True)

    if len(X_list) < 50:
        return build_offline_realistic_dataset(max_stars=150)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    groups = np.array(g_list, dtype=str)
    np.savez_compressed(DATASET_PATH, X=X, y=y, groups=groups)
    print(f"   -> Чистый датасет сохранён в {DATASET_PATH} (всего окон: {len(X)})", flush=True)
    return X, y, groups


def train_model(refresh=False, offline=False, epochs=60, batch_size=64, lr=8e-4):
    print("====================================================================", flush=True)
    print("EXOAI HUNTER // ПЕРЕСБОРКА И ОБУЧЕНИЕ TRANSITNET V3 (БЕЗ УТЕЧЕК)", flush=True)
    print("====================================================================", flush=True)

    X, y, groups = None, None, None
    if not refresh and not offline and os.path.exists(DATASET_PATH):
        try:
            with np.load(DATASET_PATH, allow_pickle=False) as d:
                if "groups" in d.files:
                    X, y, groups = d["X"], d["y"], d["groups"]
                    print(f"[1/4] Загружен сгруппированный датасет: {len(X)} окон.", flush=True)
                else:
                    print("[Info] Старый dataset_v3.npz не содержит группировки по звёздам — запускаем чистую пересборку...", flush=True)
        except Exception:
            pass

    if X is None:
        if offline:
            X, y, groups = build_offline_realistic_dataset(max_stars=150)
        else:
            X, y, groups = build_clean_dataset(n_planets=130, n_ebs=140, workers=6)

    if X is None or len(X) < 50:
        print("[Error] Не удалось собрать достаточное количество данных (проверьте fits_cache / npz_cache).", flush=True)
        return

    rng = np.random.default_rng(42)
    unique_stars = np.unique(groups)
    rng.shuffle(unique_stars)
    val_star_cnt = max(1, int(len(unique_stars) * 0.22))
    val_stars = set(unique_stars[:val_star_cnt])

    val_mask = np.array([g in val_stars for g in groups], dtype=bool)
    train_mask = ~val_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    print(f"[3/4] Разделение по звёздам: Train={len(X_train)} окон (планет: {n_pos}, двойных/FP: {n_neg}) | Val={len(X_val)} окон (новых звёзд: {val_star_cnt})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = TensorDataset(torch.tensor(X_train).unsqueeze(1), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val).unsqueeze(1), torch.tensor(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=use_amp)

    model = TransitNet().to(device)
    model.classifier[3] = nn.Dropout(0.45).to(device)

    pos_w = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = 0.0
    best_state = None

    print(f"   -> Старт обучения на {torch.cuda.get_device_name(0) if use_amp else 'CPU'} (эпох: {epochs})...", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_corr, tr_tot = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            bx = bx + torch.randn_like(bx) * 0.05
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(bx).squeeze(-1)
                loss = criterion(out, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item() * len(by)
            preds = (torch.sigmoid(out) >= 0.5).float()
            tr_corr += int((preds == by).sum().item())
            tr_tot += len(by)

        scheduler.step()

        model.eval()
        val_loss, val_corr, val_tot = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(bx).squeeze(-1)
                    loss = criterion(out, by)
                val_loss += loss.item() * len(by)
                preds = (torch.sigmoid(out) >= 0.5).float()
                val_corr += int((preds == by).sum().item())
                val_tot += len(by)

        tr_acc = 100.0 * tr_corr / max(tr_tot, 1)
        val_acc = 100.0 * val_corr / max(val_tot, 1)
        avg_tr_loss = tr_loss / max(tr_tot, 1)
        avg_val_loss = val_loss / max(val_tot, 1)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"   * Эпоха {ep:02d}/{epochs:02d} | Loss: {avg_tr_loss:.4f} | Train: {tr_acc:.1f}% | "
                f"Val: {val_acc:.1f}% (ValLoss: {avg_val_loss:.4f})",
                flush=True,
            )

    if best_state is not None:
        torch.save(best_state, MODEL_V3_PATH)
        torch.save(best_state, MODEL_V2_PATH)
        print(f"[4/4] ГОТОВО! Чистые веса сохранены в transit_model_v3.pth (Лучшая точность Val на новых звёздах: {best_val_acc:.1f}%)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение TransitNet v3")
    parser.add_argument("--refresh", action="store_true", help="Пересобрать датасет заново")
    parser.add_argument("--offline", action="store_true", help="Сразу использовать локальный кэш fits_cache/npz_cache")
    parser.add_argument("--epochs", type=int, default=60, help="Количество эпох")
    args = parser.parse_args()
    train_model(refresh=args.refresh, offline=args.offline, epochs=args.epochs)
