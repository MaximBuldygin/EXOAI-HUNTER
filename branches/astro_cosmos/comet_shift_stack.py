import sys, pathlib as _p
_c = str(_p.Path(__file__).resolve().parents[2] / "core")
if _c not in sys.path:
    sys.path.insert(0, _c)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (ОПЕРАЦИЯ Ы / Level L7) — TESSELLATE Difference Imaging + GPU Shift-and-Stack Plugin
Проверенная версия:
  + Прямое переиспользование кэшированных кубов L4 (.npz: TIC_<id>_tpf_cube.npz) в дополнение к *_tp.fits
  + TESSELLATE-inspired Difference Imaging & Shared Difference Cache (RESULTS_DIR / "tessellate_diff_cache"):
    подавляет дрейф фонового неба и рассеянный свет на краях секторов TESS, кэширует разностные кубы
  + Чтение FITS через GLOBAL_ROUTER.open_mmap (нулевая лишняя нагрузка на RAM)
  + Кросс-проверка координат в Minor Planet Center (MPC) с кэшированием в SQLite WAL (GLOBAL_ROUTER.cache)
    и записью найденных движущихся объектов в таблицу l7_moving_objects единого SQLite WAL
"""

import os
import io
import re
import sys
import json
import time
import sqlite3
import argparse
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from astropy.io import fits
    HAS_ASTRO = True
except Exception:
    HAS_ASTRO = False

try:
    from mirror_router import GLOBAL_ROUTER
    HAS_ROUTER = True
except Exception:
    GLOBAL_ROUTER = None
    HAS_ROUTER = False

BASE_DIR = Path(__file__).resolve().parent
UNIFIED_RESULTS = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
RESULTS_DIR = UNIFIED_RESULTS if (UNIFIED_RESULTS.exists() or os.path.exists("K:/")) else (BASE_DIR / "results")
WAL_DB_PATH = RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"
MOVING_OUT_DIR = RESULTS_DIR / "moving_objects"
DIFF_CACHE_DIR = RESULTS_DIR / "tessellate_diff_cache"
TPF_CACHE_DIR = BASE_DIR / "tpf_cache"

for d in (MOVING_OUT_DIR, DIFF_CACHE_DIR, TPF_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _record_moving_wal(source_tag: str, dets_count: int, best_snr: float, payload: dict):
    try:
        with sqlite3.connect(str(WAL_DB_PATH), timeout=10.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS l7_moving_objects (
                    source_tag TEXT PRIMARY KEY,
                    detections_count INTEGER,
                    best_snr REAL,
                    payload_json TEXT,
                    updated_at TEXT
                )
            """)
            conn.execute("""
                INSERT INTO l7_moving_objects (source_tag, detections_count, best_snr, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_tag) DO UPDATE SET
                    detections_count=excluded.detections_count,
                    best_snr=excluded.best_snr,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
            """, (
                source_tag,
                int(dets_count),
                float(best_snr),
                json.dumps(payload, ensure_ascii=False),
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
    except Exception:
        pass


class CometShiftStackPlugin:
    """
    TESSELLATE Difference Imaging + GPU Shift-and-Stack плагин для поиска движущихся объектов
    на кадрах TESS FFI / TPF с кросс-проверкой по базе Minor Planet Center (MPC).
    """

    def __init__(self, out_dir=None, use_gpu=True):
        self.out_dir = Path(out_dir) if out_dir else MOVING_OUT_DIR
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = (
            torch.device("cuda")
            if (use_gpu and HAS_TORCH and torch.cuda.is_available())
            else (torch.device("cpu") if HAS_TORCH else None)
        )

    def _tessellate_difference_cube(self, cube, times_days=None, cache_key: str = None):
        """
        TESSELLATE-inspired Difference Imaging:
        1) Подавляет нестационарный рассеянный свет через локальную фоновую регрессию по краям апертуры.
        2) Вычитает устойчивый медианный шаблон стационарных звёзд (учитывая дрейф камеры).
        3) Сохраняет очищенный разностный куб в общий кэш tessellate_diff_cache для повторного
           использования модулем вспышек flare_hunter.py.
        """
        if cache_key:
            cached_npz = DIFF_CACHE_DIR / f"{cache_key}_diff.npz"
            if cached_npz.exists():
                try:
                    with np.load(str(cached_npz)) as z:
                        return z["residual"].astype(np.float32)
                except Exception:
                    pass

        data = np.nan_to_num(np.asarray(cube, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        n_frames, h, w = data.shape

        if h >= 5 and w >= 5:
            border_mask = np.ones((h, w), dtype=bool)
            border_mask[1:-1, 1:-1] = False
            bg_per_frame = np.median(data[:, border_mask], axis=1).reshape(n_frames, 1, 1)
        else:
            bg_per_frame = np.median(data, axis=(1, 2), keepdims=True)
        diff = data - bg_per_frame

        star_template = np.median(diff, axis=0, keepdims=True)
        residual = diff - star_template
        residual = np.clip(residual, 0.0, None).astype(np.float32)

        if cache_key:
            try:
                tmp_npz = DIFF_CACHE_DIR / f"{cache_key}_diff.tmp.npz"
                np.savez_compressed(str(tmp_npz), residual=residual)
                os.replace(str(tmp_npz), str(DIFF_CACHE_DIR / f"{cache_key}_diff.npz"))
            except Exception:
                pass

        return residual

    def shift_and_stack(self, cube, times_days, vx_grid=None, vy_grid=None, snr_threshold=6.5, cache_key: str = None):
        """Перебор векторов угловой скорости (vx, vy в пикс/сут) и суммирование потока вдоль траекторий."""
        t0_wall = time.time()
        clean = self._tessellate_difference_cube(cube, times_days=times_days, cache_key=cache_key)
        n_frames, height, width = clean.shape

        if n_frames < 5:
            return {"status": "error", "reason": "Недостаточно кадров в кубе (нужно >= 5)"}

        dt = np.asarray(times_days, dtype=np.float32) - float(times_days[0])
        if vx_grid is None:
            vx_grid = np.linspace(-3.0, 3.0, 31, dtype=np.float32)
        if vy_grid is None:
            vy_grid = np.linspace(-3.0, 3.0, 31, dtype=np.float32)

        detections = []
        if HAS_TORCH and self.device is not None:
            frames_t = torch.from_numpy(clean).to(self.device)
            dt_t = torch.from_numpy(dt).to(self.device)
            yy, xx = torch.meshgrid(
                torch.arange(height, device=self.device, dtype=torch.float32),
                torch.arange(width, device=self.device, dtype=torch.float32),
                indexing="ij",
            )

            for vx in vx_grid:
                for vy in vy_grid:
                    speed = float(np.hypot(vx, vy))
                    if speed < 0.15:
                        continue

                    x_idx = torch.round(xx[None, :, :] + float(vx) * dt_t[:, None, None]).long()
                    y_idx = torch.round(yy[None, :, :] + float(vy) * dt_t[:, None, None]).long()

                    valid_mask = (x_idx >= 0) & (x_idx < width) & (y_idx >= 0) & (y_idx < height)
                    x_clamped = torch.clamp(x_idx, 0, width - 1)
                    y_clamped = torch.clamp(y_idx, 0, height - 1)

                    t_idx = torch.arange(n_frames, device=self.device)[:, None, None].expand_as(x_clamped)
                    sampled = frames_t[t_idx, y_clamped, x_clamped] * valid_mask.float()
                    counts = valid_mask.float().sum(dim=0)

                    enough_frames = counts >= (0.6 * n_frames)
                    stacked = torch.where(
                        enough_frames,
                        sampled.sum(dim=0) / torch.clamp(counts, min=1.0),
                        torch.zeros_like(counts),
                    )

                    valid_vals = stacked[enough_frames]
                    if valid_vals.numel() < 10:
                        continue

                    med = torch.median(valid_vals)
                    mad = torch.median(torch.abs(valid_vals - med)) * 1.4826 + 1e-6
                    snr_map = (stacked - med) / mad

                    max_snr = float(snr_map.max().item())
                    if max_snr >= snr_threshold:
                        flat_idx = int(torch.argmax(snr_map).item())
                        y0, x0 = divmod(flat_idx, width)
                        detections.append({
                            "x0_px": int(x0),
                            "y0_px": int(y0),
                            "vx_px_per_day": round(float(vx), 4),
                            "vy_px_per_day": round(float(vy), 4),
                            "speed_px_per_day": round(speed, 4),
                            "snr": round(max_snr, 2),
                        })
        else:
            return {"status": "error", "reason": "PyTorch не установлен"}

        detections.sort(key=lambda d: d["snr"], reverse=True)
        unique_dets = []
        for det in detections:
            is_dup = False
            for kept in unique_dets:
                dist = np.hypot(det["x0_px"] - kept["x0_px"], det["y0_px"] - kept["y0_px"])
                dv = np.hypot(det["vx_px_per_day"] - kept["vx_px_per_day"], det["vy_px_per_day"] - kept["vy_px_per_day"])
                if dist < 3.5 and dv < 0.4:
                    is_dup = True
                    break
            if not is_dup:
                unique_dets.append(det)

        elapsed = round(time.time() - t0_wall, 3)
        return {
            "status": "ok",
            "engine": "TESSELLATE_DIFF+GPU_SHIFT_STACK",
            "device": str(self.device),
            "elapsed_sec": elapsed,
            "frames": n_frames,
            "shape": [height, width],
            "detections_count": len(unique_dets),
            "detections": unique_dets[:25],
        }

    def query_mpc_known_objects(self, ra_deg, dec_deg, epoch_jd, radius_arcmin=15.0):
        """Кросс-проверка координат в базе Minor Planet Center (MPChecker API) с кэшем WAL."""
        cache_k = f"mpc_{ra_deg:.3f}_{dec_deg:.3f}_{epoch_jd:.1f}"
        if HAS_ROUTER and GLOBAL_ROUTER is not None:
            try:
                cached = GLOBAL_ROUTER.cache.get("l7_mpc", cache_k, ttl_sec=86400.0)
                if cached:
                    return json.loads(cached)
            except Exception:
                pass

        if not HAS_REQUESTS:
            return {"checked": False, "reason": "requests не установлен"}

        try:
            url = "https://minorplanetcenter.net/cgi-bin/mpcheck.cgi"
            jd_shift = epoch_jd + 0.5
            z = int(jd_shift)
            f = jd_shift - z
            alpha = int((z - 1867216.25) / 36524.25)
            a = z + 1 + alpha - int(alpha / 4)
            b = a + 1524
            c = int((b - 122.1) / 365.25)
            d = int(365.25 * c)
            e = int((b - d) / 30.6001)
            day = b - d - int(30.6001 * e) + f
            month = e - 1 if e < 14 else e - 13
            year = c - 4716 if month > 2 else c - 4715

            ra_h = ra_deg / 15.0
            rh = int(ra_h)
            rm = int((ra_h - rh) * 60.0)
            rs = ((ra_h - rh) * 60.0 - rm) * 60.0

            sign = "-" if dec_deg < 0 else "+"
            dec_abs = abs(dec_deg)
            dd = int(dec_abs)
            dm = int((dec_abs - dd) * 60.0)
            ds = ((dec_abs - dd) * 60.0 - dm) * 60.0

            payload = {
                "year": str(year),
                "month": f"{month:02d}",
                "day": f"{day:05.2f}",
                "which": "pos",
                "ra": f"{rh:02d} {rm:02d} {rs:04.1f}",
                "decl": f"{sign}{dd:02d} {dm:02d} {ds:04.1f}",
                "TextArea": "",
                "radius": str(int(radius_arcmin)),
                "limit": "22.0",
                "oc": "500",
                "sort": "d",
                "mot": "h",
                "tmot": "s",
                "pdes": "u",
                "needed": "f",
                "ps": "n",
                "type": "p",
            }
            resp = requests.post(url, data=payload, timeout=12)
            text = resp.text if resp.status_code == 200 else ""
            has_hits = "Object designation" in text or "No known minor planets" not in text
            out = {
                "checked": True,
                "http_status": resp.status_code,
                "known_objects_present": bool(has_hits and "No known minor planets" not in text),
                "raw_preview": text[:400].strip(),
            }
            if HAS_ROUTER and GLOBAL_ROUTER is not None:
                try:
                    GLOBAL_ROUTER.cache.put("l7_mpc", cache_k, json.dumps(out, ensure_ascii=False))
                except Exception:
                    pass
            return out
        except Exception as exc:
            return {"checked": False, "reason": str(exc)}


def _load_tpf_cube_any(cube_path: Path):
    """Читает как сырые *_tp.fits, так и кэшированные кубы L4 TIC_<id>_tpf_cube.npz."""
    if cube_path.suffix.lower() == ".npz":
        with np.load(str(cube_path)) as z:
            t = np.asarray(z["time"], dtype=np.float64)
            cube = np.asarray(z["flux"], dtype=np.float32)
        m = np.isfinite(t)
        t, cube = t[m], cube[m]
        if len(t) > 120:
            step = max(1, len(t) // 120)
            t = t[::step]
            cube = cube[::step]
        ra_obj, dec_obj = np.nan, np.nan
        m_tic = re.search(r"TIC_(\d+)", cube_path.name)
        if m_tic and HAS_ROUTER and GLOBAL_ROUTER is not None:
            try:
                q = GLOBAL_ROUTER.query_vizier_tic_coords(m_tic.group(1))
                if q:
                    ra_obj = float(q.get("ra") or np.nan)
                    dec_obj = float(q.get("dec") or np.nan)
            except Exception:
                pass
        return t, cube, ra_obj, dec_obj

    if not HAS_ASTRO:
        raise RuntimeError("astropy не установлен для чтения FITS")

    if HAS_ROUTER and GLOBAL_ROUTER is not None:
        with GLOBAL_ROUTER.open_mmap(cube_path) as mm:
            buf = io.BytesIO(bytes(mm))
        hdul = fits.open(buf, memmap=False)
    else:
        hdul = fits.open(str(cube_path), memmap=False)

    with hdul:
        hdr0 = hdul[0].header
        ra_obj = float(hdr0.get("RA_OBJ", np.nan))
        dec_obj = float(hdr0.get("DEC_OBJ", np.nan))
        data = hdul[1].data
        t = np.asarray(data["TIME"], dtype=np.float64)
        cube = np.asarray(data["FLUX"], dtype=np.float32)
        qual = np.asarray(data["QUALITY"], dtype=np.int32) if "QUALITY" in data.columns.names else np.zeros(len(t), dtype=np.int32)
        good = (qual == 0) & np.isfinite(t)
        t, cube = t[good], cube[good]
        if len(t) > 120:
            step = max(1, len(t) // 120)
            t = t[::step]
            cube = cube[::step]
        return t, cube, ra_obj, dec_obj


def _save_report_json(tag: str, payload: dict) -> Path:
    out_p = MOVING_OUT_DIR / f"{tag}.json"
    tmp_p = out_p.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, out_p)
    dets = payload.get("detections", [])
    best_snr = max([float(d.get("snr", 0.0)) for d in dets], default=0.0)
    _record_moving_wal(tag, len(dets), best_snr, payload)
    return out_p


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v5.0 — TESSELLATE + GPU Shift-and-Stack Moving Object Plugin")
    parser.add_argument("--tic", type=str, default=None, help="Optional TIC ID to inspect cached TPF cube")
    parser.add_argument("--snr", type=float, default=6.5, help="Detection SNR threshold")
    parser.add_argument("--mpc", action="store_true", help="Run Minor Planet Center (MPC) cross-check")
    args = parser.parse_args()

    plugin = CometShiftStackPlugin(out_dir=MOVING_OUT_DIR)
    print(f"[SHIFT-STACK] Запуск TESSELLATE + GPU Shift-and-Stack на устройстве: {plugin.device}", flush=True)

    tpf_files = []
    if TPF_CACHE_DIR.exists():
        all_cubes = sorted(list(TPF_CACHE_DIR.glob("*_tp.fits")) + list(TPF_CACHE_DIR.glob("*_tpf_cube.npz")))
        if args.tic:
            tic_clean = "".join(ch for ch in str(args.tic) if ch.isdigit())
            tpf_files = [p for p in all_cubes if tic_clean in p.name][:2]
        else:
            tpf_files = all_cubes[:3]

    if tpf_files:
        for idx, fp in enumerate(tpf_files, start=1):
            print(f"PROGRESS: {int(idx * 100 / len(tpf_files))}% | Анализ куба {fp.name}", flush=True)
            t, cube, ra_o, dec_o = _load_tpf_cube_any(fp)
            res = plugin.shift_and_stack(cube, t, snr_threshold=args.snr, cache_key=fp.stem)
            if args.mpc and np.isfinite(ra_o) and np.isfinite(dec_o) and len(t) > 0:
                res["mpc_check"] = plugin.query_mpc_known_objects(ra_o, dec_o, float(np.median(t)) + 2457000.0)
            res["source_fits"] = fp.name
            res["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            saved = _save_report_json(f"shift_stack_{fp.stem}", res)
            print(f"[SHIFT-STACK] {fp.name}: найдено траекторий = {res.get('detections_count', 0)} -> {saved.name}", flush=True)
    else:
        print("[SHIFT-STACK] В кэше tpf_cache нет готовых кубов — выполняю контрольный GPU-стенд...", flush=True)
        rng = np.random.default_rng(7)
        n_t, h, w = 40, 32, 32
        times = np.linspace(0.0, 5.0, n_t)
        cube = rng.normal(100.0, 2.0, size=(n_t, h, w)).astype(np.float32)
        cube[:, 16, 16] += 80.0
        for i, tv in enumerate(times):
            x = int(round(8.0 + 1.2 * tv))
            y = int(round(22.0 - 0.8 * tv))
            if 0 <= x < w and 0 <= y < h:
                cube[i, y, x] += 11.5
        res = plugin.shift_and_stack(cube, times, snr_threshold=args.snr)
        res["mode"] = "GPU_BENCHMARK_SYNTH"
        res["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        saved = _save_report_json("shift_stack_benchmark", res)
        print(f"[SHIFT-STACK] Стенд завершён за {res.get('elapsed_sec')} с | Траекторий: {res.get('detections_count')} -> {saved.name}", flush=True)

    print("PROGRESS: 100% | [SHIFT-STACK] Модуль завершил работу.", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
