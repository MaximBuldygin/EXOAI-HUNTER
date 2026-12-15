import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import logging
import os
import re
import socket
import sys
import warnings

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

socket.setdefaulttimeout(20.0)
warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FITS_CACHE_DIR = os.path.join(BASE_DIR, "fits_cache")
NPZ_CACHE_DIR = os.path.join(BASE_DIR, "npz_cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATASET_PATH = os.path.join(BASE_DIR, "dataset_v4.npz")
MODEL_V4_PATH = os.path.join(BASE_DIR, "transit_model_v4.pth")
MODEL_V3_PATH = os.path.join(BASE_DIR, "transit_model_v3.pth")
MODEL_V2_PATH = os.path.join(BASE_DIR, "transit_model_v2.pth")

for d in (FITS_CACHE_DIR, NPZ_CACHE_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EXOAI-Hunter/4.0",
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


def _is_cached(tic_id):
    if os.path.exists(os.path.join(NPZ_CACHE_DIR, f"TIC_{tic_id}.npz")):
        return True
    if os.path.exists(os.path.join(NPZ_CACHE_DIR, f"{tic_id}.npz")):
        return True
    return False


def fetch_exofop_targets(limit_planets=90, limit_fp_eb=90):
    planets = []
    fps = []
    try:
        exofop_url = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
        resp = requests.get(exofop_url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        disp_col = "TFOPWG Disposition" if "TFOPWG Disposition" in df.columns else None
        df = df.dropna(subset=["TIC ID", "Period (days)", "Epoch (BJD)", "Duration (hours)"])
        df = df[(df["Period (days)"] > 0.5) & (df["Period (days)"] < 120.0)]

        if disp_col:
            df_pl = df[df[disp_col].isin(["KP", "CP"])].drop_duplicates(subset=["TIC ID"]).copy()
            df_pl["cached"] = df_pl["TIC ID"].apply(lambda x: _is_cached(str(int(x))))
            df_pl = df_pl.sort_values(by="cached", ascending=False).head(limit_planets)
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

            df_fp = df[df[disp_col].isin(["FP", "FA"])].drop_duplicates(subset=["TIC ID"]).copy()
            df_fp["cached"] = df_fp["TIC ID"].apply(lambda x: _is_cached(str(int(x))))
            df_fp = df_fp.sort_values(by="cached", ascending=False).head(limit_fp_eb)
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
        print(f"   [Info] ExoFOP пропущен ({e})", flush=True)

    return planets, fps


def fetch_tess_eb_targets(limit_eb=45):
    ebs = []
    query = (
        f"SELECT TOP {limit_eb} TIC, Per, BJD0, Wp "
        f'FROM "J/ApJS/258/16/tess-ebs" '
        f"WHERE Per > 0.5 AND Per < 90.0 AND BJD0 IS NOT NULL AND Wp > 0"
    )
    for mirror in (
        "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
        "https://tapvizier.cfa.harvard.edu/TAPVizieR/tap/sync",
    ):
        try:
            resp = requests.post(
                mirror,
                data={"request": "doQuery", "lang": "ADQL", "format": "csv", "query": query},
                headers=HEADERS,
                timeout=18,
            )
            if resp.status_code != 200 or not resp.text.strip():
                continue
            df = pd.read_csv(io.StringIO(resp.text))
            for _, r in df.iterrows():
                try:
                    tic = str(int(float(r["TIC"])))
                    per = float(r["Per"])
                    ep = float(r["BJD0"])
                    if ep > 2457000.0:
                        ep -= 2457000.0
                    dur_h = max(0.8, min(18.0, float(r["Wp"]) * per * 24.0))
                    ebs.append({
                        "tic": tic,
                        "period": per,
                        "epoch": ep,
                        "dur_h": dur_h,
                        "label": 0.0,
                    })
                except Exception:
                    continue
            if ebs:
                break
        except Exception:
            continue
    if not ebs:
        print("   [Info] TESS EB зеркало не ответило за 18с — использую локальные негативы и синтетику EB.", flush=True)
    return ebs


def fetch_local_rejected_targets():
    local_neg = []
    deep_csv = os.path.join(RESULTS_DIR, "deep_checked_candidates.csv")
    if not os.path.exists(deep_csv):
        return local_neg
    try:
        df = pd.read_csv(deep_csv, dtype={"tic_id": str})
        for _, r in df.iterrows():
            tic = re.sub(r"[^0-9]", "", str(r.get("tic_id", "")))
            if not tic:
                continue
            cat_st = str(r.get("catalog_status", "") or "")
            cent_st = str(r.get("centroid_status", "") or "")
            rp = float(r.get("rp_re", 0) or 0)
            score = float(r.get("score", 0) or 0)
            is_bad = (
                ("OFF-TARGET" in cent_st)
                or ("УЖЕ В КАТАЛОГАХ" in cat_st)
                or (rp > 22.0)
                or (score > 0 and score < 55.0)
            )
            if not is_bad:
                continue
            per = float(r.get("period", 0) or 0)
            ep = float(r.get("epoch", 0) or 0)
            dur_h = float(r.get("duration_hours", r.get("dur_h", 3.0)) or 3.0)
            if per > 0.3 and ep > 0:
                if ep > 2457000.0:
                    ep -= 2457000.0
                local_neg.append({
                    "tic": tic,
                    "period": per,
                    "epoch": ep,
                    "dur_h": max(0.5, dur_h),
                    "label": 0.0,
                })
    except Exception:
        pass
    return local_neg


def collect_local_star_curves(max_stars=140):
    curves = []
    seen = set()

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


def augment_hard_negatives_from_cache(max_stars=100):
    curves = collect_local_star_curves(max_stars=max_stars)
    if not curves:
        return [], [], []
    rng = np.random.default_rng(2026)
    X_list, y_list, g_list = [], [], []

    for tid, t, f in curves:
        s = pd.Series(f)
        trend = s.rolling(window=101, center=True, min_periods=1).median().values
        trend = np.where(trend == 0, 1.0, trend)
        det_base = (f / trend) - 1.0

        for idx in range(3):
            per = float(rng.uniform(1.0, 45.0))
            epoch = float(t[0] + rng.uniform(0.0, per))
            dur_h = float(rng.uniform(1.5, 8.0))
            dur_d = dur_h / 24.0
            half_dur_ph = (dur_d / per) * 0.5
            phase = ((t - epoch + 0.5 * per) % per) / per - 0.5
            det = det_base.copy()

            if idx == 0:
                depth = float(rng.uniform(0.0007, 0.009))
                in_tr = np.abs(phase) <= half_dur_ph
                if np.any(in_tr):
                    u = np.abs(phase[in_tr]) / max(half_dur_ph, 1e-6)
                    profile = np.sqrt(np.clip(1.0 - u ** 2, 0.0, 1.0))
                    det[in_tr] -= depth * (0.25 + 0.75 * profile)
                lbl = 1.0
            elif idx == 1:
                depth = float(rng.uniform(0.004, 0.045))
                in_tr = np.abs(phase) <= half_dur_ph
                if np.any(in_tr):
                    u = np.abs(phase[in_tr]) / max(half_dur_ph, 1e-6)
                    det[in_tr] -= depth * (1.0 - u)
                sec_ph = ((t - (epoch + 0.5 * per) + 0.5 * per) % per) / per - 0.5
                in_sec = np.abs(sec_ph) <= half_dur_ph * 0.85
                if np.any(in_sec):
                    u2 = np.abs(sec_ph[in_sec]) / max(half_dur_ph * 0.85, 1e-6)
                    det[in_sec] -= depth * float(rng.uniform(0.25, 0.75)) * (1.0 - u2)
                lbl = 0.0
            else:
                amp = float(rng.uniform(0.001, 0.012))
                det += amp * np.sin(2.0 * np.pi * phase * float(rng.choice([1.0, 2.0])))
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
                g_list.append(f"aug_{tid}")
                X_list.append(w[::-1].copy())
                y_list.append(lbl)
                g_list.append(f"aug_{tid}")

    return X_list, y_list, g_list


def load_star_lc(tic_id):
    for fn in (f"TIC_{tic_id}.npz", f"{tic_id}.npz"):
        npz_path = os.path.join(NPZ_CACHE_DIR, fn)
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
        for item in search[-2:]:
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
        t_ord, f_ord = t_all[order], f_all[order]
        try:
            np.savez_compressed(os.path.join(NPZ_CACHE_DIR, f"TIC_{tic_id}.npz"), t=t_ord, f=f_ord)
        except Exception:
            pass
        return t_ord, f_ord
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


def build_v4_dataset(workers=8):
    print("[1/4] Сбор реальных планет ExoFOP (KP/CP), затменных двойных (TESS EB) и локальных OFF-TARGET...", flush=True)
    planets, exofop_fps = fetch_exofop_targets(limit_planets=90, limit_fp_eb=90)
    tess_ebs = fetch_tess_eb_targets(limit_eb=45)
    local_negs = fetch_local_rejected_targets()

    print(
        f"   -> Планет ExoFOP: {len(planets)} | Ложных ExoFOP FP: {len(exofop_fps)} | "
        f"Затменных TESS EB: {len(tess_ebs)} | Локальных OFF-TARGET/двойных: {len(local_negs)}",
        flush=True,
    )

    seen_tics = set()
    all_recs = []
    for r in local_negs + planets + exofop_fps + tess_ebs:
        if r["tic"] not in seen_tics:
            seen_tics.add(r["tic"])
            all_recs.append(r)

    X_list, y_list, g_list = [], [], []
    if all_recs:
        total = len(all_recs)
        print(f"[2/4] Построение обучающих окон ({total} уникальных звёзд, {workers} потоков, таймаут MAST 20с)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(extract_windows_for_star, r) for r in all_recs]
            for fut in as_completed(futs):
                done += 1
                try:
                    wins, lbls, tic = fut.result(timeout=25)
                except Exception:
                    wins, lbls, tic = [], [], None
                if wins:
                    X_list.extend(wins)
                    y_list.extend(lbls)
                    g_list.extend([tic] * len(wins))
                print(f"[PROGRESS] {done}/{total} | hits={len(X_list)}", flush=True)
                if done % 10 == 0 or done == total:
                    print(f"   -> Обработано звёзд: {done}/{total} | Собрано окон: {len(X_list)}", flush=True)

    aug_X, aug_y, aug_g = augment_hard_negatives_from_cache(max_stars=100)
    if aug_X:
        X_list.extend(aug_X)
        y_list.extend(aug_y)
        g_list.extend(aug_g)
        print(f"   -> Добавлено реалистичных кривых с шумом из кэша: +{len(aug_X)} окон", flush=True)

    if len(X_list) < 50:
        return None, None, None

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    groups = np.array(g_list, dtype=str)
    np.savez_compressed(DATASET_PATH, X=X, y=y, groups=groups)
    print(f"   -> Датасет v4 сохранён в {DATASET_PATH} (всего окон: {len(X)})", flush=True)
    return X, y, groups


def train_v4_model(refresh=False, epochs=60, batch_size=64, lr=6e-4):
    print("====================================================================", flush=True)
    print("EXOAI HUNTER // БЫСТРОЕ ДООБУЧЕНИЕ TRANSITNET V4 (MAST TIMEOUT 20S)", flush=True)
    print("====================================================================", flush=True)

    X, y, groups = None, None, None
    if not refresh and os.path.exists(DATASET_PATH):
        try:
            with np.load(DATASET_PATH, allow_pickle=False) as d:
                if "groups" in d.files and len(d["X"]) >= 50:
                    X, y, groups = d["X"], d["y"], d["groups"]
                    print(f"[1/4] Загружен готовый датасет v4 из кэша: {len(X)} окон.", flush=True)
        except Exception:
            pass

    if X is None:
        X, y, groups = build_v4_dataset(workers=8)

    if X is None or len(X) < 50:
        print("[Error] Не удалось собрать достаточное количество данных для обучения.", flush=True)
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
    print(
        f"[3/4] Разделение по звёздам: Train={len(X_train)} окон (планет: {n_pos}, двойных/FP: {n_neg}) | "
        f"Val={len(X_val)} окон (новых звёзд: {val_star_cnt})",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = TensorDataset(torch.tensor(X_train).unsqueeze(1), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val).unsqueeze(1), torch.tensor(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=use_amp)

    model = TransitNet().to(device)
    if os.path.exists(MODEL_V3_PATH):
        try:
            state = torch.load(MODEL_V3_PATH, map_location=device)
            model.load_state_dict(state, strict=False)
            print("   -> Загружены базовые веса transit_model_v3.pth для тонкого дообучения.", flush=True)
        except Exception:
            pass
    model.classifier[3] = nn.Dropout(0.45).to(device)

    pos_w = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = 0.0
    best_state = None

    hw_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"   -> Старт обучения на {hw_name} (эпох: {epochs})...", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_corr, tr_tot = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            bx = bx + torch.randn_like(bx) * 0.04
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
        torch.save(best_state, MODEL_V4_PATH)
        torch.save(best_state, MODEL_V3_PATH)
        torch.save(best_state, MODEL_V2_PATH)
        print(
            f"[4/4] ГОТОВО! Веса TransitNet v4 сохранены (Лучшая точность Val на новых звёздах: {best_val_acc:.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Быстрое дообучение TransitNet v4")
    parser.add_argument("--refresh", action="store_true", help="Обновить датасет перед обучением")
    parser.add_argument("--epochs", type=int, default=60, help="Количество эпох")
    args = parser.parse_args()
    train_v4_model(refresh=args.refresh, epochs=args.epochs)
