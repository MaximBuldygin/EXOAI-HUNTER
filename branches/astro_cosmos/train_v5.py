#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
EXOAI HUNTER v5.0 (Step 4-12v4 / ОПЕРАЦИЯ Ы) — 4-Channel Multi-Scale SE TransitNet v5 Trainer
Чистая математическая реализация передовых подходов 2026 года (ExoNet Multi-View, EncoTESS Heteroscedastic Mask,
PlanetNet-MMG Multi-Scale Dilated Residual + SE Attention):
  + 4-канальный многоракурсный вход [B, 4, 201]:
      Канал 0: Глобальная фаза транзита [-0.5 .. +0.5]
      Канал 1: Локальный зум дна транзита [-2.5*T14 .. +2.5*T14] (отличает U-форму планеты от V-формы EB)
      Канал 2: Профиль разности чётных и нечётных транзитов (Odd - Even)
      Канал 3: Маска валидности и локального шума (EncoTESS heteroscedastic channel)
  + 100% обратная совместимость со старыми 1-канальными сэмплами [201] в feedback_samples.npz
    (автоматическая достройка недостающих каналов при загрузке Active Learning)
  + Symmetric Focal Loss (gamma=1.5) + Label Smoothing (0.02) + Physics-Informed Same-Class Mixup
  + ExoNet Temperature Scaling Calibration (T* через LBFGS) -> transit_temperature_calib.json
"""

import sys
import pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)

import os
import math
import json
import time
import sqlite3
import numpy as np
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS_DIR = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
RESULTS_DIR = UNIFIED_RESULTS_DIR if (UNIFIED_RESULTS_DIR.exists() or os.path.exists("K:/")) else (BASE_DIR / "results")
WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"

FEEDBACK_PATHS = [
    RESULTS_DIR / "training_feedback" / "feedback_samples.npz",
    BASE_DIR / "results" / "training_feedback" / "feedback_samples.npz",
]
WEIGHTS_V5_UNIFIED = BASE_DIR / "transit_model_v5.pth"
WEIGHTS_V4_COMPAT = BASE_DIR / "transit_model_v4.pth"
WEIGHTS_V5_DUAL = BASE_DIR / "transitnet_v5_weights.pth"
CALIB_JSON = BASE_DIR / "transit_temperature_calib.json"
CALIB_JSON_RESULTS = RESULTS_DIR / "transit_temperature_calib.json"

SEQ_LEN = 201
IN_CHANNELS = 4


def _atomic_torch_save(state_dict, target_path: Path):
    tmp_p = target_path.with_suffix(".tmp.pth")
    torch.save(state_dict, tmp_p)
    os.replace(tmp_p, target_path)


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


def upgrade_1ch_to_4ch(arr_1d: np.ndarray) -> np.ndarray:
    """Достраивает 4-канальный тензор [4, 201] из старого 1-канального вектора [201]."""
    ch0 = _norm_1d(arr_1d)
    # Канал 1: локальный зум центральной области [-0.18 .. +0.18]
    grid_full = np.linspace(-0.5, 0.5, SEQ_LEN)
    grid_zoom = np.linspace(-0.18, 0.18, SEQ_LEN)
    ch1 = _norm_1d(np.interp(grid_zoom, grid_full, ch0))
    # Канал 2: симметричная остаточная асимметрия левого и правого крыла транзита
    ch2 = _norm_1d(ch0 - ch0[::-1])
    # Канал 3: профиль локального шума / гетероскедастичности
    diff_local = np.abs(np.diff(ch0, prepend=ch0[0]))
    ch3 = _norm_1d(diff_local)
    return np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float32)


def synth_4ch_sample(n_pts=SEQ_LEN, rng=None, mode="planet") -> np.ndarray:
    """Генерирует синхронизированный 4-канальный образец [4, 201] (Global, Zoom, Odd-Even, NoiseMask)."""
    if rng is None:
        rng = np.random.default_rng()
    t_glob = np.linspace(-0.5, 0.5, n_pts, dtype=np.float32)
    width = float(rng.uniform(0.025, 0.075))
    t_zoom = np.linspace(-2.5 * width, 2.5 * width, n_pts, dtype=np.float32)

    depth = float(rng.uniform(0.0010, 0.022))
    noise_lvl = float(rng.uniform(0.00025, 0.0020))

    def _eval_profile(t_arr, phase_parity: int = 0):
        f = np.ones_like(t_arr)
        in_tr = np.abs(t_arr) < width
        u = np.clip(np.abs(t_arr[in_tr]) / max(width, 1e-5), 0.0, 1.0)
        if mode == "planet":
            f[in_tr] -= depth * np.sqrt(np.maximum(0.0, 1.0 - u ** 2))
        elif mode == "super_earth":
            se_d = float(rng.uniform(0.00035, 0.0017))
            f[in_tr] -= se_d * np.sqrt(np.maximum(0.0, 1.0 - u ** 2))
        elif mode == "zeipel":
            f[in_tr] -= depth * (1.0 - 0.35 * np.cos(np.pi * u))
        elif mode == "rm":
            s_u = t_arr[in_tr] / max(width, 1e-5)
            f[in_tr] -= depth * (1.0 - 0.25 * s_u) * np.sqrt(np.maximum(0.0, 1.0 - s_u ** 2))
        elif mode == "exocomet":
            for i, ti in enumerate(t_arr):
                if -0.4 * width < ti < 0.0:
                    f[i] -= depth * ((ti + 0.4 * width) / (0.4 * width))
                elif 0.0 <= ti < 2.4 * width:
                    f[i] -= depth * np.exp(-ti / (0.85 * width))
        elif mode == "eb":
            eb_d = float(rng.uniform(0.04, 0.22))
            f[in_tr] -= eb_d * (1.0 - u)
        elif mode == "odd_even_eb":
            d1 = float(rng.uniform(0.015, 0.07))
            d2 = d1 * float(rng.uniform(0.35, 0.65))
            use_d = d1 if phase_parity == 0 else d2
            f[in_tr] -= use_d * (1.0 - 0.65 * u)
        elif mode == "grazing_v":
            v_d = float(rng.uniform(0.006, 0.032))
            f[in_tr] -= v_d * np.maximum(0.0, 1.0 - (u ** 1.08))
        elif mode == "momentum_dump":
            step_pos = float(rng.uniform(-0.08, 0.08))
            jump = float(rng.uniform(0.004, 0.022)) * (-1.0 if rng.random() < 0.5 else 1.0)
            f[t_arr >= step_pos] += jump
        elif mode == "flare_spike":
            t0_fl = float(rng.uniform(-0.06, 0.04))
            amp = float(rng.uniform(0.008, 0.05))
            tau = float(rng.uniform(0.015, 0.05))
            m_fl = t_arr >= t0_fl
            f[m_fl] += amp * np.exp(-(t_arr[m_fl] - t0_fl) / tau)
        elif mode == "scattered_light":
            freq = float(rng.uniform(2.0, 6.0))
            amp = float(rng.uniform(0.002, 0.010))
            f += amp * np.sin(np.pi * freq * t_arr + float(rng.uniform(0, 6.28)))
        return f

    f_even_g = _eval_profile(t_glob, 0) + rng.normal(0.0, noise_lvl, size=n_pts).astype(np.float32)
    f_odd_g = _eval_profile(t_glob, 1) + rng.normal(0.0, noise_lvl, size=n_pts).astype(np.float32)
    f_glob = 0.5 * (f_even_g + f_odd_g)
    f_zoom = _eval_profile(t_zoom, 0) + rng.normal(0.0, noise_lvl * 0.85, size=n_pts).astype(np.float32)
    f_oe_diff = f_odd_g - f_even_g

    # Канал 3: EncoTESS маска валидности и локальной дисперсии (с симуляцией редких пропусков)
    mask_noise = np.ones(n_pts, dtype=np.float32)
    if rng.random() < 0.35:
        gap_c = int(rng.integers(20, n_pts - 20))
        gap_w = int(rng.integers(3, 12))
        mask_noise[max(0, gap_c - gap_w):min(n_pts, gap_c + gap_w)] = 0.0
        f_glob[mask_noise == 0.0] = 1.0
    mask_noise = mask_noise + rng.normal(0.0, 0.05, size=n_pts).astype(np.float32)

    return np.stack([
        _norm_1d(f_glob),
        _norm_1d(f_zoom),
        _norm_1d(f_oe_diff),
        _norm_1d(mask_noise),
    ], axis=0).astype(np.float32)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation внимание по каналам для выделения слабых транзитных признаков."""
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
    """Многомасштабный свёрточный блок (узкое окно k=3 + широкое окно k=7) с остаточной связью."""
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
    """
    4-канальная архитектура TransitNet v5 (Multi-Scale Residual + SE Attention + Temporal Attention Pooling).
    Формат входа: [B, 4, 201], выход: [B, 1]. Полностью синхронизирована с L1 (tic_blind_search.py).
    """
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


class TransitNetV5Dual(nn.Module):
    """Расширенный 2-классовый 4-канальный энкодер v5."""
    def __init__(self, in_channels: int = IN_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            MultiScaleResBlock1D(in_channels, 32),
            nn.MaxPool1d(2),
            MultiScaleResBlock1D(32, 64),
            nn.MaxPool1d(2),
            MultiScaleResBlock1D(64, 128),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


class FocalBCEWithLogitsLoss(nn.Module):
    """Symmetric Focal Loss с мягким сглаживанием меток."""
    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.02):
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(label_smoothing)

    def forward(self, logits, targets):
        t_smooth = targets * (1.0 - self.eps) + 0.5 * self.eps
        bce = F.binary_cross_entropy_with_logits(logits, t_smooth, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        modulating = (1.0 - p_t).clamp(min=1e-4) ** self.gamma
        return (modulating * bce).mean()


def calibrate_temperature_scaling(model, val_loader, device) -> float:
    """ExoNet Temperature Scaling Calibration (T* через LBFGS)."""
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for bx, by in val_loader:
            bx = bx.to(device)
            logits_list.append(model(bx).squeeze(1).cpu())
            labels_list.append(by.float().cpu())
    if not logits_list:
        return 1.57
    logits = torch.cat(logits_list)
    labels = torch.cat(labels_list)

    log_temp = nn.Parameter(torch.tensor([math.log(1.57)], dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)
    bce = nn.BCEWithLogitsLoss()

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.5, 5.0)
        loss = bce(logits / temp, labels)
        loss.backward()
        return loss

    try:
        optimizer.step(_closure)
        t_opt = float(torch.exp(log_temp).clamp(0.8, 3.5).item())
        return round(t_opt, 4)
    except Exception:
        return 1.57


def cleanup_heavy_cache(max_gb=2.0):
    cache_dirs = ["fits_cache", "tpf_cache", "npz_cache", "sector_cache"]
    files = []
    total = 0
    for d in cache_dirs:
        p = BASE_DIR / d
        if p.exists():
            for f in p.rglob("*"):
                if f.is_file():
                    sz = f.stat().st_size
                    total += sz
                    files.append((f.stat().st_mtime, sz, f))
    limit_bytes = max_gb * (1024 ** 3)
    if total > limit_bytes:
        files.sort(key=lambda x: x[0])
        removed = 0
        for _, sz, fp in files:
            try:
                fp.unlink()
                total -= sz
                removed += 1
                if total <= limit_bytes * 0.75:
                    break
            except Exception:
                pass
        print(f"[CACHE] Автоочистка кэша завершена: удалено {removed} старых файлов (лимит {max_gb} ГБ).", flush=True)


def load_active_learning_samples():
    """Загружает сэмплы Active Learning (поддерживает и новые [N, 4, 201], и старые [N, 201])."""
    fb_x_all, fb_y_all = [], []
    seen_keys = set()
    for fb_path in FEEDBACK_PATHS:
        if not fb_path.exists():
            continue
        try:
            with np.load(fb_path, allow_pickle=True) as fb:
                xk = "X" if "X" in fb else ("X_flux" if "X_flux" in fb else None)
                yk = "y" if "y" in fb else ("y_label" if "y_label" in fb else None)
                if not (xk and yk):
                    continue
                ax = np.asarray(fb[xk], dtype=np.float32)
                ay = np.asarray(fb[yk], dtype=np.int64).reshape(-1)
                at = list(fb["tics"]) if "tics" in fb else (list(fb["meta"]) if "meta" in fb else [f"fb_{i}" for i in range(len(ay))])
                for i in range(min(len(ax), len(ay))):
                    key = str(at[i]) if i < len(at) else f"fb_{i}"
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    sample = ax[i]
                    if sample.ndim == 2 and sample.shape[0] == IN_CHANNELS and sample.shape[1] == SEQ_LEN:
                        sample_4ch = np.stack([_norm_1d(sample[c]) for c in range(IN_CHANNELS)], axis=0)
                    else:
                        sample_4ch = upgrade_1ch_to_4ch(sample)
                    fb_x_all.append(sample_4ch)
                    fb_y_all.append(int(1 if ay[i] > 0 else 0))
            print(f"[ACTIVE LEARNING] Подключено {len(fb_x_all)} эталонов (4-канальный формат) из {fb_path}", flush=True)
        except Exception as e:
            print(f"[WARN] Ошибка чтения {fb_path}: {e}", flush=True)
    return fb_x_all, fb_y_all


def train():
    if not HAS_TORCH:
        print("[ERR] PyTorch не установлен.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[TRAIN v5] Старт обучения 4-канального Multi-Scale SE TransitNet v5 ([4, {SEQ_LEN}]) на {device} (FP16 AMP: {use_amp})", flush=True)

    rng = np.random.default_rng(2026)
    X_syn, y_syn = [], []

    pos_modes = ["planet", "super_earth", "zeipel", "rm", "exocomet"]
    neg_modes = ["eb", "odd_even_eb", "grazing_v", "momentum_dump", "flare_spike", "scattered_light", "noise"]

    for _ in range(4500):
        m = pos_modes[int(rng.integers(0, len(pos_modes)))]
        X_syn.append(synth_4ch_sample(SEQ_LEN, rng, m))
        y_syn.append(1)

    for _ in range(4500):
        m = neg_modes[int(rng.integers(0, len(neg_modes)))]
        X_syn.append(synth_4ch_sample(SEQ_LEN, rng, m))
        y_syn.append(0)

    X_syn_arr = np.array(X_syn, dtype=np.float32)  # [N, 4, 201]
    y_syn_arr = np.array(y_syn, dtype=np.int64)
    syn_perm = rng.permutation(len(X_syn_arr))
    syn_split = int(0.85 * len(X_syn_arr))

    X_train_list = list(X_syn_arr[syn_perm[:syn_split]])
    y_train_list = list(y_syn_arr[syn_perm[:syn_split]])
    X_val_list = list(X_syn_arr[syn_perm[syn_split:]])
    y_val_list = list(y_syn_arr[syn_perm[syn_split:]])

    fb_x, fb_y = load_active_learning_samples()
    if fb_x:
        fb_perm = rng.permutation(len(fb_x))
        fb_split = max(1, int(0.85 * len(fb_x))) if len(fb_x) > 1 else 1
        for idx_fb in fb_perm[:fb_split]:
            rx, ry = fb_x[int(idx_fb)], fb_y[int(idx_fb)]
            X_train_list.append(rx)
            y_train_list.append(ry)
            for _ in range(2):
                aug = rx + rng.normal(0.0, 0.035, size=(IN_CHANNELS, SEQ_LEN)).astype(np.float32)
                X_train_list.append(aug)
                y_train_list.append(ry)
        for idx_fb in fb_perm[fb_split:]:
            X_val_list.append(fb_x[int(idx_fb)])
            y_val_list.append(fb_y[int(idx_fb)])

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)
    tr_perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[tr_perm], y_train[tr_perm]

    X_val = np.array(X_val_list, dtype=np.float32)
    y_val = np.array(y_val_list, dtype=np.int64)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    epochs_total = 14
    model = TransitNet(in_channels=IN_CHANNELS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_total, eta_min=1e-5)
    criterion = FocalBCEWithLogitsLoss(gamma=1.5, label_smoothing=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    best_acc = 0.0
    for epoch in range(1, epochs_total + 1):
        model.train()
        for bx, by in train_loader:
            bx = bx.to(device)
            by_f = by.float().unsqueeze(1).to(device)

            if bx.size(0) >= 4 and rng.random() < 0.35:
                perm_b = torch.randperm(bx.size(0), device=device)
                same_cls = (by_f == by_f[perm_b]).float().unsqueeze(-1)
                lam = float(rng.uniform(0.75, 0.95))
                bx = torch.where(same_cls > 0.5, lam * bx + (1.0 - lam) * bx[perm_b], bx)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(bx)
                loss = criterion(out, by_f)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                probs = torch.sigmoid(model(bx)).squeeze(1)
                preds = (probs >= 0.5).long()
                correct += int((preds == by).sum().item())
                total += len(by)
        acc = (correct / max(1, total)) * 100.0
        if acc >= best_acc:
            best_acc = acc
            _atomic_torch_save(model.state_dict(), WEIGHTS_V5_UNIFIED)
            _atomic_torch_save(model.state_dict(), WEIGHTS_V4_COMPAT)
        print(f"Эпоха {epoch:02d}/{epochs_total} • Val Accuracy: {acc:.2f}% (Best: {best_acc:.2f}%)", flush=True)

    try:
        st_best = torch.load(str(WEIGHTS_V5_UNIFIED), map_location=device, weights_only=True)
    except TypeError:
        st_best = torch.load(str(WEIGHTS_V5_UNIFIED), map_location=device)
    model.load_state_dict(st_best)

    t_star = calibrate_temperature_scaling(model, val_loader, device)
    calib_payload = {
        "architecture": "MultiScaleResSE_TransitNet_v5_4ch",
        "in_channels": IN_CHANNELS,
        "seq_len": SEQ_LEN,
        "temperature_T_star": t_star,
        "val_accuracy_pct": round(best_acc, 3),
        "active_learning_samples": len(fb_x),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for cpath in (CALIB_JSON, CALIB_JSON_RESULTS):
        try:
            tmp_c = cpath.with_suffix(".tmp.json")
            tmp_c.write_text(json.dumps(calib_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_c, cpath)
        except Exception:
            pass
    print(f"[CALIB] ExoNet Temperature Scaling откалиброван: T* = {t_star:.4f} (сохранено в {CALIB_JSON.name})", flush=True)

    model_dual = TransitNetV5Dual(in_channels=IN_CHANNELS).to(device)
    opt_d = torch.optim.AdamW(model_dual.parameters(), lr=1.5e-3, weight_decay=1e-4)
    crit_d = nn.CrossEntropyLoss(label_smoothing=0.02)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    for _ in range(6):
        model_dual.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt_d.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_d = crit_d(model_dual(bx), by)
            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
    _atomic_torch_save(model_dual.state_dict(), WEIGHTS_V5_DUAL)

    try:
        with sqlite3.connect(str(WAL_DB_PATH), timeout=10.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS model_training_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    val_acc REAL,
                    t_star REAL,
                    al_samples INTEGER,
                    trained_at TEXT
                )
            """)
            conn.execute(
                "INSERT INTO model_training_log (val_acc, t_star, al_samples, trained_at) VALUES (?, ?, ?, ?)",
                (round(best_acc, 3), t_star, len(fb_x), time.strftime("%Y-%m-%d %H:%M:%S"))
            )
    except Exception:
        pass

    print(
        f"[OK] Веса 4-канальной модели сохранены в {WEIGHTS_V5_UNIFIED.name}, {WEIGHTS_V4_COMPAT.name} и {WEIGHTS_V5_DUAL.name} "
        f"за {time.time() - t0:.1f} сек. Точность: {best_acc:.2f}% | T*={t_star:.4f}",
        flush=True,
    )
    cleanup_heavy_cache(max_gb=2.0)


if __name__ == "__main__":
    train()
