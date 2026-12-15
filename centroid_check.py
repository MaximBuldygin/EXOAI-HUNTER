import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import lightkurve as lk

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_SECTORS = 3
MAX_TPF_FRAMES = 6000
OFFSET_THRESHOLD_PX = 0.35


def cleanup_tpf_cache():
    lk_cache = os.path.expanduser("~/.lightkurve/cache")
    if os.path.exists(lk_cache):
        for root, _, files in os.walk(lk_cache):
            for f in files:
                if f.endswith((".fits", ".fz")):
                    try:
                        os.remove(os.path.join(root, f))
                    except OSError:
                        pass


def measure_tpf_centroid(tic_id, period, t0, duration_hr):
    target_str = f"TIC {tic_id}"
    print(f"[CENTROID] Скачивание TPF для {target_str} (P={period:.4f} сут, T0={t0:.4f})...", flush=True)
    try:
        search = lk.search_targetpixelfile(target_str, mission="TESS")
    except Exception as e:
        return {"tic_id": tic_id, "status": "SEARCH_ERR", "shift_px": np.nan, "sectors": 0, "frames": 0, "note": str(e)}

    if len(search) == 0:
        return {"tic_id": tic_id, "status": "NO_TPF", "shift_px": np.nan, "sectors": 0, "frames": 0, "note": "TPF отсутствует"}

    selected = search[-MAX_SECTORS:]
    shifts = []
    used_sectors = 0
    total_frames = 0
    dur_days = max(0.02, float(duration_hr) / 24.0)
    per_sector_budget = max(500, MAX_TPF_FRAMES // max(1, len(selected)))

    for item in selected:
        if total_frames >= MAX_TPF_FRAMES:
            break
        try:
            tpf = item.download(quality_bitmask="default")
            if tpf is None:
                continue

            flux = np.nan_to_num(tpf.flux.value, nan=0.0)
            time_arr = tpf.time.value

            # Вычисляем фазу по ВСЕМ кадрам сектора до прореживания, чтобы сохранить 100% транзитных точек
            phase = ((time_arr - t0 + 0.5 * period) % period) - 0.5 * period
            in_mask = np.abs(phase) <= (0.5 * dur_days)
            out_mask = (np.abs(phase) > (1.2 * dur_days)) & (np.abs(phase) < (3.0 * dur_days))

            in_idx = np.where(in_mask)[0]
            out_idx = np.where(out_mask)[0]

            if len(in_idx) < 5 or len(out_idx) < 10:
                continue

            # Умный бюджет кадров: сохраняем 100% транзита и прореживаем только фон вне транзита
            max_out_keep = max(50, per_sector_budget - len(in_idx))
            if len(out_idx) > max_out_keep:
                step = int(np.ceil(len(out_idx) / max_out_keep))
                out_idx = out_idx[::step]

            total_frames += len(in_idx) + len(out_idx)
            used_sectors += 1

            img_out = np.nanmedian(flux[out_idx], axis=0)
            img_in = np.nanmedian(flux[in_idx], axis=0)
            diff_img = np.clip(img_out - img_in, 0, None)

            if np.sum(diff_img) <= 0 or np.sum(img_out) <= 0:
                continue

            yy, xx = np.indices(img_out.shape)
            x_star = np.sum(xx * img_out) / np.sum(img_out)
            y_star = np.sum(yy * img_out) / np.sum(img_out)

            x_tr = np.sum(xx * diff_img) / np.sum(diff_img)
            y_tr = np.sum(yy * diff_img) / np.sum(diff_img)

            shift_px = float(np.hypot(x_tr - x_star, y_tr - y_star))
            shifts.append(shift_px)
        except Exception:
            continue
        finally:
            cleanup_tpf_cache()

    if not shifts:
        return {
            "tic_id": tic_id,
            "status": "LOW_SNR_TPF",
            "shift_px": np.nan,
            "sectors": used_sectors,
            "frames": total_frames,
            "note": "Мало точек в транзите",
        }

    med_shift = float(np.median(shifts))
    verdict = "ON-TARGET" if med_shift <= OFFSET_THRESHOLD_PX else "OFF-TARGET_BLEND"
    return {
        "tic_id": tic_id,
        "status": verdict,
        "shift_px": round(med_shift, 4),
        "sectors": used_sectors,
        "frames": total_frames,
        "note": f"Порог {OFFSET_THRESHOLD_PX} px (<=3 сектора, <=6000 кадров)",
    }


def _find_ephemeris_for_tic(clean_id):
    search_files = [
        os.path.join(RESULTS_DIR, "session_new_candidates.csv"),
        os.path.join(RESULTS_DIR, "deep_checked_candidates.csv"),
        os.path.join(RESULTS_DIR, "final_13_catalogs_checked.csv"),
        os.path.join(RESULTS_DIR, "blind_candidates.csv"),
        os.path.join(BASE_DIR, "deep_check_results.csv"),
        os.path.join(BASE_DIR, "candidates.csv"),
    ]
    for fpath in search_files:
        if os.path.exists(fpath):
            try:
                df = pd.read_csv(fpath)
                tic_cols = [c for c in df.columns if "tic" in c.lower()]
                if not tic_cols:
                    continue
                tcol = tic_cols[0]
                sub = df[df[tcol].astype(str).str.replace("TIC", "", regex=False).str.strip() == clean_id]
                if not sub.empty:
                    row = sub.iloc[0]
                    per = float(row.get("period", row.get("Period", 3.5)))
                    t0 = float(row.get("epoch", row.get("t0", row.get("T0", 2000.0))))
                    dur = float(row.get("duration_hours", row.get("duration_hr", row.get("dur_hr", 2.5))))
                    return (clean_id, per, t0, dur)
            except Exception:
                pass
    return (clean_id, 3.5, 2000.0, 2.5)


def load_targets(single_tic=None, only_new=False):
    if single_tic:
        clean_id = str(single_tic).replace("TIC", "").strip()
        return [_find_ephemeris_for_tic(clean_id)]

    if only_new:
        sess_path = os.path.join(RESULTS_DIR, "session_new_candidates.csv")
        if not os.path.exists(sess_path):
            return []
        try:
            df = pd.read_csv(sess_path)
            if df.empty:
                return []
            tic_cols = [c for c in df.columns if "tic" in c.lower()]
            if not tic_cols:
                return []
            tcol = tic_cols[0]
            targets = []
            for _, row in df.drop_duplicates(subset=[tcol]).iterrows():
                tid = str(row[tcol]).replace("TIC", "").strip()
                per = float(row.get("period", row.get("Period", 3.5)))
                t0 = float(row.get("epoch", row.get("t0", row.get("T0", 2000.0))))
                dur = float(row.get("duration_hours", row.get("duration_hr", row.get("dur_hr", 2.5))))
                targets.append((tid, per, t0, dur))
            return targets
        except Exception:
            return []

    search_files = [
        os.path.join(RESULTS_DIR, "deep_checked_candidates.csv"),
        os.path.join(RESULTS_DIR, "final_13_catalogs_checked.csv"),
        os.path.join(RESULTS_DIR, "blind_candidates.csv"),
        os.path.join(BASE_DIR, "deep_check_results.csv"),
        os.path.join(BASE_DIR, "candidates.csv"),
    ]
    targets = []
    for fpath in search_files:
        if os.path.exists(fpath):
            try:
                df = pd.read_csv(fpath)
                tic_cols = [c for c in df.columns if "tic" in c.lower()]
                if not tic_cols:
                    continue
                tcol = tic_cols[0]
                for _, row in df.head(30).iterrows():
                    tid = str(row[tcol]).replace("TIC", "").strip()
                    per = float(row.get("period", row.get("Period", 3.5)))
                    t0 = float(row.get("epoch", row.get("t0", row.get("T0", 2000.0))))
                    dur = float(row.get("duration_hours", row.get("duration_hr", row.get("dur_hr", 2.5))))
                    targets.append((tid, per, t0, dur))
                if targets:
                    break
            except Exception:
                pass
    return targets


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0 TPF Centroid Check")
    parser.add_argument("--tic", type=str, default=None, help="Проверить конкретный TIC ID")
    parser.add_argument("--only-new", action="store_true", help="Проверить только свежих кандидатов текущего сеанса")
    args = parser.parse_args()

    targets = load_targets(single_tic=args.tic, only_new=args.only_new)
    if not targets:
        print("[CENTROID] Новых кандидатов для проверки центроида нет — пропуск.", flush=True)
        return

    out_res = os.path.join(RESULTS_DIR, "centroid_results.csv")
    out_root = os.path.join(BASE_DIR, "centroid_results.csv")

    existing = {}
    for p in (out_res, out_root):
        if os.path.exists(p):
            try:
                df_ex = pd.read_csv(p)
                tcol = [c for c in df_ex.columns if "tic" in c.lower()][0]
                for _, r in df_ex.iterrows():
                    tid_k = str(r[tcol]).replace("TIC", "").strip()
                    existing[tid_k] = r.to_dict()
            except Exception:
                pass

    mode_str = "ТОЛЬКО НОВЫЕ СЕАНСА (--only-new)" if args.only_new else "ОЧЕРЕДЬ ЦЕЛЕЙ"
    print(f"[CENTROID] Старт проверки центроидов [{mode_str}] ({len(targets)} целей | лимит: {MAX_SECTORS} сектора / {MAX_TPF_FRAMES} кадров)...", flush=True)
    for tid, per, t0, dur in targets:
        res = measure_tpf_centroid(tid, per, t0, dur)
        existing[str(tid)] = res
        print(f"  -> TIC {res['tic_id']}: {res['status']} | сдвиг={res['shift_px']} px | секторов={res['sectors']} | кадров={res['frames']}", flush=True)

    df_out = pd.DataFrame(list(existing.values()))
    df_out.to_csv(out_res, index=False, encoding="utf-8")
    df_out.to_csv(out_root, index=False, encoding="utf-8")
    print(f"[CENTROID] Результаты сохранены в {out_res}", flush=True)


if __name__ == "__main__":
    main()
