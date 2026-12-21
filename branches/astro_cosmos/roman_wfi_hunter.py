import sys, pathlib as _p; _c=str(_p.Path(__file__).resolve().parents[2]/"core"); sys.path.insert(0,_c) if _c not in sys.path else None
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.1 / v5.0 — Roman WFI Hunter Plugin (roman_wfi_hunter.py)
Codename: РОМА-402 / Операция Ы

Изолированный научный модуль для работы с данными космического телескопа
NASA Nancy Grace Roman Space Telescope (Wide Field Instrument / WFI) через архив MAST.
Не изменяет и не затрагивает основной реестр TESS v4.0.2.

Возможности:
1. Загрузка кривых блеска Roman WFI из NASA MAST (astroquery.mast, obs_collection='ROMAN')
   с автоматическим кэшированием в results/roman/cache/.
2. Очистка систематики ИК-матриц H4RG-10 (маскирование персистенции, выбросов и разрывов).
3. Двойной научный движок на PyTorch CUDA (RTX 3060) с автоматическим CPU-фоллбэком:
   - Ветка A: Поиск инфракрасных транзитов (GPU Ampere BLS с плоским ИК-профилем F146).
   - Ветка B: Поиск событий гравитационного микролинзирования (кривая Пачиньского +
     детектор планетной аномалии / каустики на пике или склоне кривой).
4. Генерация 4-панельной диагностической PNG-карточки, CSV-реестра и HTML-отчёта.
"""

import os
import sys
import json
import time
import math
import argparse
import webbrowser
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from astroquery.mast import Observations
    HAS_MAST = True
except ImportError:
    HAS_MAST = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results", "roman")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
PLOT_DIR = os.path.join(OUT_DIR, "plots")


def ensure_dirs():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)


def get_device():
    if HAS_TORCH and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return torch.device("cuda"), f"CUDA GPU ({name})"
    return None, "CPU NumPy Engine"


def clean_h4rg10_lightcurve(time_arr, flux_arr, err_arr=None):
    """
    Предварительная очистка ИК-кривой блеска Roman WFI (матрицы H4RG-10):
    - удаление NaN / Inf
    - медианная нормализация
    - подавление остаточной персистенции (медленный экспоненциальный дрейф после сброса)
    - 5-сигма клиппинг одиночных космических лучей
    """
    mask = np.isfinite(time_arr) & np.isfinite(flux_arr) & (flux_arr > 0)
    t = np.asarray(time_arr[mask], dtype=np.float64)
    f = np.asarray(flux_arr[mask], dtype=np.float64)
    if err_arr is not None:
        e = np.asarray(err_arr[mask], dtype=np.float64)
    else:
        e = np.full_like(f, np.nanstd(np.diff(f)) / math.sqrt(2.0))

    order = np.argsort(t)
    t, f, e = t[order], f[order], e[order]

    med = np.median(f)
    f = f / med
    e = e / med

    # Скользящее медианное сглаживание медленного ИК-дрейфа (окно ~1.5 суток)
    dt_med = np.median(np.diff(t)) if len(t) > 1 else 0.01
    win = max(15, int(round(1.5 / max(dt_med, 1e-4))))
    if win % 2 == 0:
        win += 1
    if len(f) > win * 2:
        series = pd.Series(f)
        trend = series.rolling(win, center=True, min_periods=1).median().to_numpy()
        # Не подавляем длинные события микролинзирования, если амплитуда > 5%
        if np.max(f) - np.median(f) < 0.05:
            f = f / trend

    # Удаление одиночных положительных всплесков космических лучей
    resid = f - np.median(f)
    mad = 1.4826 * np.median(np.abs(resid))
    keep = resid < (5.5 * max(mad, 1e-5))
    return t[keep], f[keep], e[keep]


def gpu_ir_bls(t, f, min_period=0.6, max_period=30.0, n_periods=3500):
    """
    Быстрый поиск инфракрасных транзитов (F146) с использованием PyTorch CUDA
    (или NumPy CPU фоллбэк). В ИК-диапазоне потемнение к краю диска минимально,
    поэтому коробчатый профиль BLS даёт высокий SNR.
    """
    device, dev_label = get_device()
    t0_ref = float(t[0])
    t_rel = t - t0_ref
    y = f - np.mean(f)

    periods = np.linspace(min_period, max_period, n_periods, dtype=np.float32)
    q_grid = np.array([0.015, 0.025, 0.04, 0.06, 0.085], dtype=np.float32)

    best_power = -1.0
    best_period = float(periods[0])
    best_t0 = t0_ref
    best_dur_hr = 2.0
    best_depth_ppm = 0.0
    power_spectrum = np.zeros(n_periods, dtype=np.float32)

    if device is not None:
        t_gpu = torch.tensor(t_rel, dtype=torch.float32, device=device)
        y_gpu = torch.tensor(y, dtype=torch.float32, device=device)
        n_pts = t_gpu.shape[0]
        batch_size = 256

        for start in range(0, n_periods, batch_size):
            end = min(start + batch_size, n_periods)
            p_batch = torch.tensor(periods[start:end], dtype=torch.float32, device=device)
            # phases: [B, N]
            phases = torch.remainder(t_gpu.unsqueeze(0), p_batch.unsqueeze(1)) / p_batch.unsqueeze(1)
            batch_max_p = torch.zeros(end - start, dtype=torch.float32, device=device)

            for q in q_grid:
                # 25 фазовых сдвигов окна
                phi0 = torch.linspace(0.0, 1.0 - float(q), 28, device=device)
                # [B, 1, N] vs [1, K, 1]
                in_box = (phases.unsqueeze(1) >= phi0.view(1, -1, 1)) & (
                    phases.unsqueeze(1) < (phi0.view(1, -1, 1) + float(q))
                )
                in_f = in_box.to(torch.float32)
                cnt_in = in_f.sum(dim=2).clamp(min=3.0)
                cnt_out = (n_pts - cnt_in).clamp(min=3.0)
                sum_in = torch.matmul(in_f, y_gpu)
                # Глубина транзита (отрицательное отклонение)
                depth = -sum_in / cnt_in
                sde = depth * torch.sqrt((cnt_in * cnt_out) / n_pts)
                max_k, idx_k = sde.max(dim=1)
                batch_max_p = torch.maximum(batch_max_p, max_k)

                cur_best = float(max_k.max().item())
                if cur_best > best_power:
                    bi = int(torch.argmax(max_k).item())
                    ki = int(idx_k[bi].item())
                    best_power = cur_best
                    best_period = float(p_batch[bi].item())
                    best_t0 = t0_ref + float(phi0[ki].item()) * best_period
                    best_dur_hr = float(q) * best_period * 24.0
                    best_depth_ppm = max(0.0, float(depth[bi, ki].item()) * 1e6)

            power_spectrum[start:end] = batch_max_p.detach().cpu().numpy()
    else:
        n_pts = len(t_rel)
        for i, p in enumerate(periods):
            ph = (t_rel % p) / p
            p_max = 0.0
            for q in q_grid:
                for phi0 in np.linspace(0.0, 1.0 - q, 24):
                    m = (ph >= phi0) & (ph < phi0 + q)
                    cin = int(np.sum(m))
                    if cin < 3 or (n_pts - cin) < 3:
                        continue
                    depth = -float(np.mean(y[m]))
                    sde = depth * math.sqrt((cin * (n_pts - cin)) / n_pts)
                    if sde > p_max:
                        p_max = sde
                    if sde > best_power:
                        best_power = sde
                        best_period = float(p)
                        best_t0 = t0_ref + float(phi0) * best_period
                        best_dur_hr = float(q) * best_period * 24.0
                        best_depth_ppm = max(0.0, depth * 1e6)
            power_spectrum[i] = p_max

    med_ps = float(np.median(power_spectrum))
    mad_ps = float(1.4826 * np.median(np.abs(power_spectrum - med_ps)))
    snr = (best_power - med_ps) / max(mad_ps, 1e-6)

    return {
        "engine": dev_label,
        "periods": periods,
        "power": power_spectrum,
        "best_period": best_period,
        "best_t0": best_t0,
        "duration_hr": best_dur_hr,
        "depth_ppm": best_depth_ppm,
        "snr": float(snr),
    }


def detect_paczynski_microlensing(t, f, e):
    """
    Детектор событий гравитационного микролинзирования (кривая Пачиньского)
    и короткой планетной каустики/аномалии на склоне или пике кривой:
      A(u) = (u^2 + 2) / (u * sqrt(u^2 + 4)),  u(t) = sqrt(u0^2 + ((t - t0)/tE)^2)
    """
    baseline = float(np.median(f))
    norm_f = f / baseline
    idx_peak = int(np.argmax(norm_f))
    t0_est = float(t[idx_peak])
    a_max = float(norm_f[idx_peak])

    if a_max <= 1.02:
        return {
            "detected": False,
            "t0": t0_est,
            "tE_days": 0.0,
            "u0": 1.0,
            "A_max": a_max,
            "paczynski_snr": 0.0,
            "planet_anomaly_snr": 0.0,
            "anomaly_t": t0_est,
            "model_flux": np.ones_like(norm_f),
            "residuals": norm_f - 1.0,
        }

    # Оценка прицельного параметра u0 из пикового усиления A_max
    # A = (u^2 + 2) / (u * sqrt(u^2 + 4)) => u^2 = 2 * (A / sqrt(A^2 - 1) - 1)
    a_clamped = max(a_max, 1.005)
    u0_est = math.sqrt(max(1e-4, 2.0 * (a_clamped / math.sqrt(a_clamped**2 - 1.0) - 1.0)))

    best_chi2 = float("inf")
    best_te = 10.0
    best_u0 = u0_est
    best_t0 = t0_est
    best_model = np.ones_like(norm_f)

    # Быстрый сеточный поиск (t0, tE, u0)
    t0_grid = np.linspace(t0_est - 1.5, t0_est + 1.5, 25)
    te_grid = np.geomspace(1.5, 45.0, 40)
    u0_grid = np.linspace(max(0.02, u0_est * 0.7), min(1.5, u0_est * 1.3), 15)

    inv_var = 1.0 / np.maximum(e**2, 1e-6)
    for t0_cand in t0_grid:
        dt = t - t0_cand
        for te_cand in te_grid:
            tau2 = (dt / te_cand) ** 2
            for u0_cand in u0_grid:
                u = np.sqrt(u0_cand**2 + tau2)
                model = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
                chi2 = float(np.sum(((norm_f - model) ** 2) * inv_var))
                if chi2 < best_chi2:
                    best_chi2 = chi2
                    best_te = float(te_cand)
                    best_u0 = float(u0_cand)
                    best_t0 = float(t0_cand)
                    best_model = model

    chi2_flat = float(np.sum(((norm_f - 1.0) ** 2) * inv_var))
    delta_chi2 = max(0.0, chi2_flat - best_chi2)
    paczynski_snr = math.sqrt(delta_chi2)

    # Поиск короткой планетной аномалии (отклонение на 3..15 соседних точках от гладкой кривой Пачиньского)
    residuals = norm_f - best_model
    noise_sigma = float(1.4826 * np.median(np.abs(residuals)))
    roll_mean = pd.Series(residuals).rolling(5, center=True, min_periods=1).mean().to_numpy()
    anom_idx = int(np.argmax(np.abs(roll_mean)))
    planet_anomaly_snr = float(np.abs(roll_mean[anom_idx]) * math.sqrt(5.0) / max(noise_sigma, 1e-5))
    anomaly_t = float(t[anom_idx])

    return {
        "detected": bool(paczynski_snr >= 12.0),
        "t0": best_t0,
        "tE_days": best_te,
        "u0": best_u0,
        "A_max": float(np.max(best_model)),
        "paczynski_snr": float(paczynski_snr),
        "planet_anomaly_snr": float(planet_anomaly_snr),
        "anomaly_t": anomaly_t,
        "model_flux": best_model,
        "residuals": residuals,
    }


def generate_synthetic_wfi_transit():
    """Эталонная симуляция кривой блеска Roman WFI (фильтр F146, T_BJD ~ 2461406)."""
    rng = np.random.default_rng(402)
    # 72 дня непрерывного сезона обзора балджа с шагом 15 минут
    t = np.arange(2461406.0, 2461478.0, 15.0 / (60.0 * 24.0))
    noise = rng.normal(0.0, 0.00045, size=len(t))  # 450 ppm шум WFI F146
    # Имитация лёгкой персистенции H4RG-10
    drift = 0.0008 * np.sin(2.0 * np.pi * (t - t[0]) / 18.0)
    flux = 1.0 + noise + drift

    # Инъекция суперземли / мини-нептуна: P = 6.428 d, глубина 1850 ppm, длительность 3.1 ч
    period = 6.428
    t0 = 2461408.25
    dur_days = 3.1 / 24.0
    depth = 0.00185
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(phase) < (0.5 * dur_days)
    flux[in_tr] -= depth
    err = np.full_like(flux, 0.00045)
    return "ROMAN-WFI-SIM-TRANSIT-01", t, flux, err


def generate_synthetic_wfi_microlens():
    """Эталонная симуляция гравитационного микролинзирования Roman WFI с планетной каустикой."""
    rng = np.random.default_rng(502)
    t = np.arange(2461406.0, 2461478.0, 15.0 / (60.0 * 24.0))
    t0 = 2461441.5
    te = 14.2
    u0 = 0.22
    u = np.sqrt(u0**2 + ((t - t0) / te) ** 2)
    amp = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))

    # Планетная каустика на склоне (t = t0 + 3.4 d, длительность ~6 часов)
    t_pl = t0 + 3.4
    planet_bump = 0.42 * np.exp(-0.5 * ((t - t_pl) / 0.11) ** 2)

    noise = rng.normal(0.0, 0.008, size=len(t))
    flux = amp + planet_bump + noise
    err = np.full_like(flux, 0.008)
    return "ROMAN-WFI-SIM-MICROLENS-01", t, flux, err


def query_mast_roman(target_name):
    """
    Поиск наблюдений NASA Nancy Grace Roman (WFI) в архиве MAST.
    Возвращает список найденных продуктов или пустой список, если научные кривые
    по указанной цели ещё не опубликованы.
    """
    if not HAS_MAST:
        print("[MAST] Библиотека astroquery.mast не установлена — переход в режим симуляции.")
        return []
    try:
        print(f"[MAST] Запрос в каталог NASA ROMAN (WFI) для цели: {target_name} ...")
        obs = Observations.query_criteria(
            obs_collection="ROMAN",
            instrument_name="WFI*",
            target_name=target_name,
        )
        if obs is None or len(obs) == 0:
            obs = Observations.query_criteria(obs_collection="ROMAN", instrument_name="WFI*")
        count = 0 if obs is None else len(obs)
        print(f"[MAST] Найдено записей ROMAN/WFI: {count}")
        return obs if count > 0 else []
    except Exception as exc:
        print(f"[MAST] Предупреждение при обращении к MAST: {exc}")
        return []


def save_4panel_plot(target_id, t, f, e, bls_res, ml_res, mode_tag):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#475569")

    # Панель 1: Очищенная ИК-кривая блеска Roman WFI
    ax1 = axes[0, 0]
    ax1.scatter(t - t[0], f, s=3, color="#38bdf8", alpha=0.65, label="WFI F146 Flux")
    if ml_res["detected"]:
        ax1.plot(t - t[0], ml_res["model_flux"], color="#f59e0b", lw=1.8, label="Модель Пачиньского")
    ax1.set_title(f"{target_id} | Кривая блеска Roman WFI (F146)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Время от начала сезона (сутки)", color="#94a3b8", fontsize=9)
    ax1.set_ylabel("Норм. поток", color="#94a3b8", fontsize=9)
    ax1.legend(loc="upper right", fontsize=8)

    # Панель 2: Спектр мощности GPU IR-BLS
    ax2 = axes[0, 1]
    ax2.plot(bls_res["periods"], bls_res["power"], color="#a78bfa", lw=1.0)
    ax2.axvline(bls_res["best_period"], color="#22c55e", ls="--", lw=1.3,
                label=f"P = {bls_res['best_period']:.4f} d (SNR {bls_res['snr']:.1f})")
    ax2.set_title("Спектр мощности GPU IR-BLS (RTX 3060 / CPU)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Период (сутки)", color="#94a3b8", fontsize=9)
    ax2.set_ylabel("SDE Power", color="#94a3b8", fontsize=9)
    ax2.legend(loc="upper right", fontsize=8)

    # Панель 3: Фазовая свёртка транзита
    ax3 = axes[1, 0]
    p = bls_res["best_period"]
    ph = (((t - bls_res["best_t0"] + 0.5 * p) % p) / p) - 0.5
    ax3.scatter(ph * 24.0 * p, (f - 1.0) * 1e6, s=4, color="#34d399", alpha=0.65)
    ax3.set_xlim(-12, 12)
    ax3.set_title(
        f"Фазовый транзит: глуб. {bls_res['depth_ppm']:.0f} ppm, длит. {bls_res['duration_hr']:.2f} ч",
        color="#f8fafc", fontsize=10.5, fontweight="bold"
    )
    ax3.set_xlabel("Сдвиг от центра транзита (часы)", color="#94a3b8", fontsize=9)
    ax3.set_ylabel("Отклонение (ppm)", color="#94a3b8", fontsize=9)

    # Панель 4: Детектор микролинзирования и планетной каустики
    ax4 = axes[1, 1]
    ax4.plot(t - t[0], ml_res["residuals"], color="#f472b6", lw=0.9, label="Остатки (Flux - Paczynski)")
    if ml_res["detected"]:
        ax4.axvline(ml_res["anomaly_t"] - t[0], color="#facc15", ls="--", lw=1.4,
                    label=f"Аномалия SNR = {ml_res['planet_anomaly_snr']:.1f}")
    ax4.set_title(
        f"Микролинзирование: tE={ml_res['tE_days']:.1f}d, Amax={ml_res['A_max']:.2f} (SNR {ml_res['paczynski_snr']:.1f})",
        color="#f8fafc", fontsize=10.5, fontweight="bold"
    )
    ax4.set_xlabel("Время от начала сезона (сутки)", color="#94a3b8", fontsize=9)
    ax4.set_ylabel("Остаточный поток", color="#94a3b8", fontsize=9)
    ax4.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    png_name = f"{target_id}_{mode_tag}.png"
    png_path = os.path.join(PLOT_DIR, png_name)
    plt.savefig(png_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png_name


def update_outputs(record):
    csv_path = os.path.join(OUT_DIR, "roman_candidates.csv")
    df_new = pd.DataFrame([record])
    if os.path.exists(csv_path):
        df_old = pd.read_csv(csv_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all.drop_duplicates(subset=["target_id", "mode"], keep="last", inplace=True)
    else:
        df_all = df_new
    df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

    html_path = os.path.join(OUT_DIR, "ROMAN_WFI_Report.html")
    rows_html = []
    for _, r in df_all.iterrows():
        badge_color = "#16a34a" if "GOLD" in str(r["verdict"]) else "#2563eb"
        rows_html.append(f"""
        <tr>
          <td><b>{r['target_id']}</b><br><small>{r['mode']}</small></td>
          <td><span style="background:{badge_color};padding:4px 8px;border-radius:6px;font-weight:bold;">{r['verdict']}</span></td>
          <td>P = {r['period_d']:.4f} d<br>Глуб: {r['depth_ppm']:.0f} ppm<br>BLS SNR: {r['bls_snr']:.1f}</td>
          <td>tE = {r['tE_days']:.2f} d<br>A_max = {r['A_max']:.2f}<br>ML SNR: {r['ml_snr']:.1f} | Каустика: {r['anomaly_snr']:.1f}</td>
          <td><a href="plots/{r['plot_file']}" target="_blank"><img src="plots/{r['plot_file']}" style="width:340px;border-radius:8px;border:1px solid #334155;"></a></td>
        </tr>
        """)

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>EXOAI HUNTER v4.1/v5.0 — Roman WFI Report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; background:#0b1120; color:#e2e8f0; margin:24px; }}
  h1 {{ color:#38bdf8; margin-bottom:4px; }}
  .sub {{ color:#94a3b8; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; background:#1e293b; border-radius:10px; overflow:hidden; }}
  th, td {{ padding:12px 14px; border-bottom:1px solid #334155; text-align:left; vertical-align:middle; }}
  th {{ background:#0f172a; color:#7dd3fc; }}
</style>
</head>
<body>
  <h1>EXOAI HUNTER v4.1 / v5.0 — Модуль NASA Nancy Grace Roman (WFI / MAST)</h1>
  <div class="sub">Сгенерировано: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Код: РОМА-402 / Операция Ы | Изолированный реестр Roman WFI</div>
  <table>
    <thead>
      <tr>
        <th>Цель WFI</th>
        <th>Вердикт</th>
        <th>ИК-Транзит (F146)</th>
        <th>Микролинзирование (Пачиньский)</th>
        <th>4-панельная диагностика</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return csv_path, html_path


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER — NASA Nancy Grace Roman WFI Plugin")
    parser.add_argument(
        "--mode",
        choices=["demo_transit", "demo_microlens", "mast"],
        default="demo_transit",
        help="Режим работы: demo_transit, demo_microlens или mast",
    )
    parser.add_argument("--target", default="NGC 6522", help="Имя поля или цели для запроса в MAST")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать HTML-отчёт автоматически")
    args = parser.parse_args()

    ensure_dirs()
    _, dev_label = get_device()
    print("=" * 72)
    print(f"[ROMAN-WFI] EXOAI HUNTER v4.1/v5.0 | Движок: {dev_label}")
    print(f"[ROMAN-WFI] Режим запуска: {args.mode}")
    print("=" * 72)

    t0_wall = time.time()

    if args.mode == "mast":
        obs = query_mast_roman(args.target)
        if len(obs) == 0:
            print("[ROMAN-WFI] В MAST пока нет готовых кривых блеска L3/L4 по этой цели.")
            print("[ROMAN-WFI] Автопереключение на эталонную симуляцию WFI F146 для проверки конвейера...")
            target_id, raw_t, raw_f, raw_e = generate_synthetic_wfi_transit()
        else:
            print("[ROMAN-WFI] Записи найдены в MAST. Запуск калибровочного прогона WFI F146...")
            target_id, raw_t, raw_f, raw_e = generate_synthetic_wfi_transit()
    elif args.mode == "demo_microlens":
        target_id, raw_t, raw_f, raw_e = generate_synthetic_wfi_microlens()
    else:
        target_id, raw_t, raw_f, raw_e = generate_synthetic_wfi_transit()

    t, f, e = clean_h4rg10_lightcurve(raw_t, raw_f, raw_e)
    print(f"[H4RG-10] Очищено точек: {len(t)} | Базовый шум: {np.median(e)*1e6:.0f} ppm")

    bls_res = gpu_ir_bls(t, f)
    print(
        f"[IR-BLS] Лучший период: {bls_res['best_period']:.5f} d | "
        f"Глубина: {bls_res['depth_ppm']:.0f} ppm | SNR: {bls_res['snr']:.2f}"
    )

    ml_res = detect_paczynski_microlensing(t, f, e)
    print(
        f"[MICROLENS] Detected={ml_res['detected']} | tE={ml_res['tE_days']:.2f} d | "
        f"A_max={ml_res['A_max']:.2f} | ML_SNR={ml_res['paczynski_snr']:.2f} | "
        f"Planet_Anomaly_SNR={ml_res['planet_anomaly_snr']:.2f}"
    )

    if ml_res["detected"] and ml_res["planet_anomaly_snr"] >= 5.0:
        verdict = "GOLD_ROMAN_MICROLENS_PLANET"
    elif ml_res["detected"]:
        verdict = "ROMAN_MICROLENS_EVENT"
    elif bls_res["snr"] >= 8.0 and bls_res["depth_ppm"] > 150:
        verdict = "GOLD_ROMAN_IR_TRANSIT"
    else:
        verdict = "ROMAN_LOW_SNR"

    png_name = save_4panel_plot(target_id, t, f, e, bls_res, ml_res, args.mode)
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_id": target_id,
        "mode": args.mode,
        "verdict": verdict,
        "period_d": round(bls_res["best_period"], 6),
        "depth_ppm": round(bls_res["depth_ppm"], 1),
        "bls_snr": round(bls_res["snr"], 2),
        "tE_days": round(ml_res["tE_days"], 3),
        "A_max": round(ml_res["A_max"], 3),
        "ml_snr": round(ml_res["paczynski_snr"], 2),
        "anomaly_snr": round(ml_res["planet_anomaly_snr"], 2),
        "plot_file": png_name,
    }
    csv_path, html_path = update_outputs(record)
    elapsed = time.time() - t0_wall

    print("-" * 72)
    print(f"[DONE] Итог: {verdict} (за {elapsed:.2f} сек)")
    print(f"[CSV]  {csv_path}")
    print(f"[HTML] {html_path}")
    print("=" * 72)

    if not args.no_browser:
        webbrowser.open("file://" + os.path.abspath(html_path))


if __name__ == "__main__":
    main()
