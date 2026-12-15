import argparse
import json
import logging
import os
import re
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FITS_CACHE_DIR = os.path.join(BASE_DIR, "fits_cache")
NPZ_CACHE_DIR = os.path.join(BASE_DIR, "npz_cache")
PLOTS_DIR = os.path.join(BASE_DIR, "deep_plots")
META_CACHE_PATH = os.path.join(BASE_DIR, "tic_meta_cache.json")
BLIND_CSV = os.path.join(RESULTS_DIR, "blind_candidates.csv")
SESSION_NEW_CSV = os.path.join(RESULTS_DIR, "session_new_candidates.csv")
DEEP_CSV = os.path.join(RESULTS_DIR, "deep_checked_candidates.csv")
MODEL_V4_PATH = os.path.join(BASE_DIR, "transit_model_v4.pth")
MODEL_V3_PATH = os.path.join(BASE_DIR, "transit_model_v3.pth")
MODEL_V2_PATH = os.path.join(BASE_DIR, "transit_model_v2.pth")

for d in (RESULTS_DIR, FITS_CACHE_DIR, NPZ_CACHE_DIR, PLOTS_DIR):
    os.makedirs(d, exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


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


def load_ai_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for p in (MODEL_V4_PATH, MODEL_V3_PATH, MODEL_V2_PATH):
        if os.path.exists(p):
            try:
                m = TransitNet().to(device)
                m.load_state_dict(torch.load(p, map_location=device))
                m.eval()
                return m, device, os.path.basename(p)
            except Exception:
                pass
    return None, device, "none"


def load_meta_cache():
    if os.path.exists(META_CACHE_PATH):
        try:
            with open(META_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_meta_cache(cache):
    try:
        with open(META_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def get_stellar_params(tic_id, meta_cache):
    tid = str(tic_id)
    if tid in meta_cache and meta_cache[tid].get("r_star") is not None:
        return meta_cache[tid]

    info = {"r_star": 1.0, "teff": 5700.0, "ra": None, "dec": None}
    try:
        from astroquery.vizier import Vizier
        v = Vizier(columns=["TIC", "RAJ2000", "DEJ2000", "Rad", "Teff"], row_limit=1, timeout=12)
        res = v.query_constraints(catalog="IV/39/tic82", TIC=tid)
        if res and len(res) > 0 and len(res[0]) > 0:
            row = res[0][0]
            if not np.ma.is_masked(row["Rad"]) and float(row["Rad"]) > 0:
                info["r_star"] = float(row["Rad"])
            if not np.ma.is_masked(row["Teff"]) and float(row["Teff"]) > 0:
                info["teff"] = float(row["Teff"])
            if not np.ma.is_masked(row["RAJ2000"]):
                info["ra"] = float(row["RAJ2000"])
            if not np.ma.is_masked(row["DEJ2000"]):
                info["dec"] = float(row["DEJ2000"])
            meta_cache[tid] = info
            return info
    except Exception:
        pass

    meta_cache[tid] = info
    return info


def load_lightcurve_fast(tic_id):
    npz_path = os.path.join(NPZ_CACHE_DIR, f"TIC_{tic_id}.npz")
    if os.path.exists(npz_path):
        try:
            with np.load(npz_path, allow_pickle=False) as d:
                if len(d["t"]) >= 100:
                    return d["t"], d["f"], str(d["secs"].item()), "NPZ-кэш"
        except Exception:
            pass

    import lightkurve as lk
    search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC")
    if search is None or len(search) == 0:
        search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
    if search is None or len(search) == 0:
        return None, None, "", "нет данных"

    times, fluxes, secs = [], [], []
    for item in search[-8:]:
        try:
            lc = item.download(download_dir=FITS_CACHE_DIR)
            if lc is None:
                continue
            lc = lc.remove_nans()
            t = np.asarray(lc.time.value, dtype=np.float64)
            f = np.asarray(lc.flux.value, dtype=np.float64)
            med = np.nanmedian(f)
            if np.isfinite(med) and med > 0 and len(t) >= 100:
                times.append(t)
                fluxes.append(f / med)
                s = getattr(lc, "sector", None)
                if s is not None:
                    secs.append(f"S{int(s)}")
        except Exception:
            pass

    if not times:
        return None, None, "", "нет данных"

    t_cat = np.concatenate(times)
    f_cat = np.concatenate(fluxes)
    order = np.argsort(t_cat)
    t_cat, f_cat = t_cat[order], f_cat[order]
    sec_str = "+".join(dict.fromkeys(secs)) if secs else f"N{len(times)}"

    try:
        np.savez_compressed(npz_path, t=t_cat, f=f_cat, secs=np.array(sec_str))
    except Exception:
        pass

    return t_cat, f_cat, sec_str, "FITS-кэш"


def detrend_gpu(flux, device, window=101):
    n = len(flux)
    if n < window:
        med = np.median(flux)
        return (flux / med) - 1.0 if med != 0 else flux - 1.0
    tf = torch.tensor(flux, dtype=torch.float32, device=device).view(1, 1, -1)
    pad = window // 2
    padded = torch.nn.functional.pad(tf, (pad, pad), mode="reflect")
    smooth = torch.nn.functional.avg_pool1d(padded, kernel_size=window, stride=1)
    trend = smooth.view(-1).cpu().numpy()[:n]
    trend = np.where(trend == 0, 1.0, trend)
    return (flux / trend) - 1.0


def ai_score(model, device, vec_201):
    if model is None:
        return 0.5
    x = np.asarray(vec_201, dtype=np.float32)
    std = np.std(x)
    if std > 0:
        x = (x - np.median(x)) / std
    tx = torch.tensor(x, dtype=torch.float32, device=device).view(1, 1, -1)
    with torch.no_grad():
        return float(torch.sigmoid(model(tx)).item())


def evaluate_and_plot(tic_id, row_in, model, device, model_name, meta_cache):
    t0_bench = time.time()
    t, f, secs, src_tag = load_lightcurve_fast(tic_id)
    if t is None:
        return None

    det = detrend_gpu(f, device=device, window=101)
    period = float(row_in["period"])
    epoch = float(row_in["epoch"])
    dur_h = float(row_in["duration_hours"])
    dur_d = dur_h / 24.0

    phase = ((t - epoch + 0.5 * period) % period) / period - 0.5
    half_dur_ph = max(0.002, (dur_d / period) * 0.5)

    in_tr = np.abs(phase) <= half_dur_ph
    out_tr = np.abs(phase) > (half_dur_ph * 2.5)
    if np.sum(in_tr) < 5 or np.sum(out_tr) < 20:
        return None

    depth = max(0.0, float(np.median(det[out_tr]) - np.median(det[in_tr])))
    depth_ppm = depth * 1e6
    sigma_out = float(np.std(det[out_tr]))
    snr = (depth / sigma_out) * np.sqrt(np.sum(in_tr)) if sigma_out > 0 else 0.0

    transit_num = np.floor((t - epoch + 0.5 * period) / period).astype(int)
    even_in = in_tr & (transit_num % 2 == 0)
    odd_in = in_tr & (transit_num % 2 != 0)
    even_ppm = max(0.0, -float(np.median(det[even_in])) * 1e6) if np.any(even_in) else depth_ppm
    odd_ppm = max(0.0, -float(np.median(det[odd_in])) * 1e6) if np.any(odd_in) else depth_ppm
    oe_diff_pct = abs(even_ppm - odd_ppm) / max(depth_ppm, 1.0) * 100.0

    sec_phase = ((t - (epoch + 0.5 * period) + 0.5 * period) % period) / period - 0.5
    in_sec = np.abs(sec_phase) <= half_dur_ph
    sec_ppm = max(0.0, -float(np.median(det[in_sec])) * 1e6) if np.sum(in_sec) >= 5 else 0.0
    sec_ratio = sec_ppm / max(depth_ppm, 1.0)

    core_in = np.abs(phase) <= (half_dur_ph * 0.35)
    wing_in = (np.abs(phase) > (half_dur_ph * 0.55)) & (np.abs(phase) <= (half_dur_ph * 0.95))
    if np.sum(core_in) >= 3 and np.sum(wing_in) >= 3:
        core_d = max(1e-7, -float(np.median(det[core_in])))
        wing_d = max(0.0, -float(np.median(det[wing_in])))
        flatness_ratio = wing_d / core_d
    else:
        flatness_ratio = 0.75

    half_win = min(0.5, (dur_d / period) * 4.0)
    win_mask = np.abs(phase) <= half_win
    if np.sum(win_mask) < 30:
        win_mask = np.abs(phase) <= 0.15
    bins = np.linspace(-half_win, half_win, 202)
    dig = np.digitize(phase[win_mask], bins)
    binned_201 = np.array([
        np.median(det[win_mask][dig == i]) if np.any(dig == i) else 0.0
        for i in range(1, 202)
    ], dtype=np.float32)

    ai_prob = ai_score(model, device, binned_201)

    star = get_stellar_params(tic_id, meta_cache)
    r_star = star["r_star"]
    rp_re = r_star * 109.1 * np.sqrt(max(depth, 0.0))

    score = 0.0
    score += min(30.0, (snr / 12.0) * 30.0)
    score += ai_prob * 35.0
    score += max(0.0, 15.0 * (1.0 - min(oe_diff_pct, 50.0) / 50.0))
    score += max(0.0, 10.0 * (1.0 - min(sec_ratio, 0.5) / 0.5))
    score += 10.0 if flatness_ratio >= 0.55 else 4.0

    radius_flag = ""
    if rp_re > 22.0:
        score = min(score, 39.0)
        radius_flag = f" [Отсечка по радиусу: Rp={rp_re:.1f} R⊕ > 22 R⊕ — затменная двойная]"

    score = round(float(np.clip(score, 0.0, 100.0)), 1)

    if rp_re > 22.0:
        verdict = f"Затменная двойная / звёздный компаньон (Rp={rp_re:.1f} R⊕ > 22 R⊕)."
    elif score >= 75.0:
        verdict = "Провал формы экзопланеты, без посторонней засветки. Можно готовить к отправке."
    elif score >= 45.0:
        verdict = "Требует дополнительной проверки (умеренный SNR или форма сигнала)."
    else:
        verdict = "Высокая вероятность ложного срабатывания (шум / двойная звезда)."

    cat_status = str(row_in.get("catalog_status", "") or "").strip()
    if cat_status.lower() == "nan":
        cat_status = ""
    if cat_status:
        verdict += f" | Базы: {cat_status}"

    plot_path = os.path.join(PLOTS_DIR, f"TIC_{tic_id}_deep.png")
    fig = plt.figure(figsize=(14, 7.5), dpi=110)
    fig.suptitle(f"EXOAI HUNTER Deep Check: TIC {tic_id} ({secs}) | SCORE: {score:.1f}/100", fontsize=12, fontweight="bold")

    ax1 = fig.add_subplot(2, 3, 1)
    step = max(1, len(t) // 4000)
    ax1.scatter(t[::step], det[::step] * 1e6, s=2, alpha=0.5, color="#3b82f6")
    ax1.set_title("1. Детрендированная кривая (ppm)", fontsize=9)
    ax1.set_xlabel("BTJD (дни)", fontsize=8)

    ax2 = fig.add_subplot(2, 3, 2)
    ph_hours = phase * period * 24.0
    m_zoom = np.abs(ph_hours) <= max(dur_h * 3.0, 6.0)
    ax2.scatter(ph_hours[m_zoom], det[m_zoom] * 1e6, s=3, alpha=0.35, color="#64748b")
    ax2.plot(np.linspace(-half_win, half_win, 201) * period * 24.0, binned_201 * 1e6, color="#ef4444", lw=2)
    ax2.set_title(f"2. Фазовый транзит (SNR={snr:.1f}, Rp={rp_re:.1f} Re)", fontsize=9)
    ax2.set_xlabel("Часы от центра транзита", fontsize=8)

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.bar(["Чётные (Even)", "Нечётные (Odd)"], [even_ppm, odd_ppm], color=["#10b981", "#f59e0b"], width=0.5)
    ax3.set_title(f"3. Odd-Even тест (разница {oe_diff_pct:.1f}%)", fontsize=9)
    ax3.set_ylabel("Глубина (ppm)", fontsize=8)

    ax4 = fig.add_subplot(2, 3, 4)
    sec_h = sec_phase * period * 24.0
    m_sec = np.abs(sec_h) <= max(dur_h * 3.0, 6.0)
    ax4.scatter(sec_h[m_sec], det[m_sec] * 1e6, s=3, alpha=0.4, color="#8b5cf6")
    ax4.axhline(0, color="gray", ls="--", lw=1)
    ax4.set_title(f"4. Фаза 0.5 (Вторичное: {sec_ppm:.0f} ppm)", fontsize=9)

    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(binned_201, color="#0284c7", lw=2)
    ax5.set_title(f"5. Окно {model_name} (AI={ai_prob*100:.1f}%)", fontsize=9)

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    summary_lines = [
        f"TIC ID: {tic_id}",
        f"Секторы: {secs}",
        f"Период P: {period:.6f} дн.",
        f"Эпоха T0: {epoch:.4f} BTJD",
        f"Глубина: {depth_ppm:.0f} ppm",
        f"R_star: {r_star:.2f} R_sun",
        f"Размер объекта Rp: {rp_re:.2f} R_earth",
        f"Форма дна (U/V): {flatness_ratio:.2f}",
        f"Сводка ТВ (S/N): {snr:.1f}",
        f"ИТОГ SCORE: {score:.1f} / 100",
    ]
    summary_txt = "\n".join(summary_lines)
    ax6.text(0.05, 0.92, summary_txt, va="top", family="monospace", fontsize=8.5,
             bbox=dict(boxstyle="round", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_path)
    plt.close(fig)

    dt = time.time() - t0_bench
    res_row = {
        "tic_id": str(tic_id),
        "sector": secs,
        "period": round(period, 6),
        "epoch": round(epoch, 6),
        "duration_hours": round(dur_h, 3),
        "depth_ppm": round(depth_ppm, 1),
        "snr": round(snr, 2),
        "ai_prob": round(ai_prob, 4),
        "rp_re": round(rp_re, 2),
        "oe_diff_pct": round(oe_diff_pct, 1),
        "sec_ppm": round(sec_ppm, 1),
        "flatness": round(flatness_ratio, 2),
        "score": score,
        "verdict": verdict,
        "catalog_status": cat_status,
        "plot_path": plot_path,
    }
    return res_row, src_tag, dt, radius_flag


def parse_args():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0 Deep Check (TransitNet v4)")
    parser.add_argument("tics", nargs="*", help="Список TIC ID (через пробел или запятую)")
    parser.add_argument("--all", action="store_true", help="Проверить всех кандидатов")
    parser.add_argument("--only-new", action="store_true", help="Проверить только свежих кандидатов текущего сеанса")
    parser.add_argument("--tic", type=str, default="", help="Одиночный или список TIC ID")
    parser.add_argument("--period", type=float, default=None, help="Ручной период (дн.)")
    parser.add_argument("--epoch", type=float, default=None, help="Ручная эпоха T0 (BTJD)")
    parser.add_argument("--duration", type=float, default=None, help="Ручная длительность (часы)")
    return parser.parse_args()


def extract_tic_list(args):
    raw_items = list(args.tics)
    if args.tic:
        raw_items.append(args.tic)
    wanted = []
    for item in raw_items:
        if item in ("--all", "--only-new"):
            continue
        for part in re.split(r"[,;\s]+", str(item).strip()):
            clean = re.sub(r"[^0-9]", "", part)
            if clean and clean not in wanted:
                wanted.append(clean)
    return wanted


def main():
    args = parse_args()
    wanted_tics = extract_tic_list(args)

    src_csv = SESSION_NEW_CSV if (args.only_new and os.path.exists(SESSION_NEW_CSV)) else BLIND_CSV

    df_blind = pd.DataFrame()
    if os.path.exists(src_csv):
        try:
            df_blind = pd.read_csv(src_csv, dtype={"tic_id": str})
            if not df_blind.empty:
                df_blind["tic_clean"] = df_blind["tic_id"].apply(lambda x: re.sub(r"[^0-9]", "", str(x)))
        except Exception as e:
            print(f"[Warn] Ошибка чтения {os.path.basename(src_csv)}: {e}", flush=True)

    existing = {}
    if os.path.exists(DEEP_CSV):
        try:
            df_ex = pd.read_csv(DEEP_CSV, dtype={"tic_id": str})
            for _, r in df_ex.iterrows():
                tid = re.sub(r"[^0-9]", "", str(r["tic_id"]))
                existing[tid] = r.to_dict()
        except Exception:
            pass

    targets = []
    if args.only_new:
        if df_blind.empty:
            print("[DeepCheck] В текущем сеансе новых кандидатов нет — пропуск.", flush=True)
            return
        for _, row in df_blind.drop_duplicates(subset=["tic_clean"]).iterrows():
            targets.append((row["tic_clean"], row.to_dict()))
    elif args.all or not wanted_tics:
        if len(df_blind) == 0:
            print("[Error] Не найден results/blind_candidates.csv или он пуст.", flush=True)
            return
        for _, row in df_blind.drop_duplicates(subset=["tic_clean"]).iterrows():
            targets.append((row["tic_clean"], row.to_dict()))
    else:
        for tid in wanted_tics:
            row_dict = None
            if len(df_blind) > 0:
                match = df_blind[df_blind["tic_clean"] == tid]
                if len(match) > 0:
                    row_dict = match.iloc[0].to_dict()
            if row_dict is None and os.path.exists(BLIND_CSV):
                try:
                    df_b_full = pd.read_csv(BLIND_CSV, dtype={"tic_id": str})
                    df_b_full["tic_clean"] = df_b_full["tic_id"].apply(lambda x: re.sub(r"[^0-9]", "", str(x)))
                    m2 = df_b_full[df_b_full["tic_clean"] == tid]
                    if len(m2) > 0:
                        row_dict = m2.iloc[0].to_dict()
                except Exception:
                    pass
            if row_dict is None and tid in existing:
                row_dict = dict(existing[tid])
            if row_dict is None and args.period is not None and args.epoch is not None:
                row_dict = {
                    "tic_id": tid,
                    "period": args.period,
                    "epoch": args.epoch,
                    "duration_hours": args.duration if args.duration is not None else 2.5,
                    "catalog_status": "",
                }
            if row_dict is not None:
                if args.period is not None:
                    row_dict["period"] = args.period
                if args.epoch is not None:
                    row_dict["epoch"] = args.epoch
                if args.duration is not None:
                    row_dict["duration_hours"] = args.duration
                targets.append((tid, row_dict))
            else:
                print(f"[Warn] TIC {tid} не найден в blind_candidates.csv и не заданы --period/--epoch.", flush=True)

    if len(targets) == 0:
        print("[Warn] Нет подходящих целей для Deep Check.", flush=True)
        return

    model, device, model_name = load_ai_model()
    meta_cache = load_meta_cache()

    total = len(targets)
    done = 0
    hits = 0
    for tid, row in targets:
        done += 1
        print(f"[DeepCheck] Анализ TIC {tid} (модель: {model_name})...", flush=True)
        try:
            out = evaluate_and_plot(tid, row, model, device, model_name, meta_cache)
        except Exception as e:
            print(f"   [Error] Сбой при анализе TIC {tid}: {e}", flush=True)
            print(f"[PROGRESS] {done}/{total} | hits={hits}", flush=True)
            continue

        if out is not None:
            res_row, src_tag, dt, radius_flag = out
            existing[tid] = res_row
            if res_row["score"] >= 75.0 and res_row["rp_re"] <= 22.0:
                hits += 1
            print(
                f"   >>> TIC {tid} ({src_tag}, {dt:.1f}с): SCORE={res_row['score']:.1f}/100 | "
                f"SNR={res_row['snr']:.1f} | Rp={res_row['rp_re']:.1f} Re | AI={res_row['ai_prob']*100:.1f}%{radius_flag}",
                flush=True,
            )
            save_meta_cache(meta_cache)
            df_step = pd.DataFrame(list(existing.values()))
            df_step.sort_values(by="score", ascending=False, inplace=True)
            df_step.to_csv(DEEP_CSV, index=False)
        else:
            print(f"   [Skip] TIC {tid}: недостаточно точек кривой.", flush=True)

        print(f"[PROGRESS] {done}/{total} | hits={hits}", flush=True)

    save_meta_cache(meta_cache)
    if existing:
        df_final = pd.DataFrame(list(existing.values()))
        df_final.sort_values(by="score", ascending=False, inplace=True)
        df_final.to_csv(DEEP_CSV, index=False)
    print(f"[Done] Deep Check завершён. Обновлено отчётов: {done} -> results/deep_checked_candidates.csv", flush=True)


if __name__ == "__main__":
    main()
