#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Multi-Sector TPF Centroid Shift & 4-Panel Gaia DR3 Mapper
Control Word: CLARET-41
- Hard 35-second network timeout on NASA MAST TPF search/download (zero hangs)
- Reads ephemerides from verified_registry.csv, deep_checked_candidates.csv, blind_candidates.csv, or CLI flags
- 4-panel LATTE-style pixel diagnostic: Out-of-Transit + Difference + Pixel SNR + Gaia DR3 WCS Overlay
- Updates verified_registry.csv & centroid_checked_candidates.csv + builds ExoFOP/Zooniverse ZIP pack
"""

import os
import sys
import json
import socket
import zipfile
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import lightkurve as lk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from exoai_core import (
    SESSION_ID,
    normalize_tic,
    load_registry,
    is_already_verified,
    upsert_registry_row,
    emit_progress,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "deep_plots"
ZIPS_DIR = RESULTS_DIR / "submission_packs"
SUMMARY_CSV = RESULTS_DIR / "centroid_results.csv"
CHECKED_CSV = RESULTS_DIR / "centroid_checked_candidates.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
ZIPS_DIR.mkdir(parents=True, exist_ok=True)

MAX_SECTORS = 3
MAX_TPF_FRAMES = 6000
OFFSET_THRESHOLD_PX = 0.35
TESS_PIXEL_ARCSEC = 21.0
TPF_NETWORK_TIMEOUT_SEC = 35.0
GAIA_QUERY_TIMEOUT_SEC = 18.0

socket.setdefaulttimeout(TPF_NETWORK_TIMEOUT_SEC)


def run_with_timeout(func, timeout_sec: float, *args, **kwargs):
    """Запускает сетевую операцию с жёстким таймаутом, чтобы MAST никогда не вешал поток."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def cleanup_tpf_cache():
    lk_cache = Path.home() / ".lightkurve" / "cache"
    if lk_cache.exists():
        for root, _, files in os.walk(lk_cache):
            for f in files:
                if f.endswith((".fits", ".fz")):
                    try:
                        os.remove(os.path.join(root, f))
                    except OSError:
                        pass


def load_fallback_ephemeris_map() -> dict:
    """Читает эфемериды из deep_checked_candidates.csv, rechecked_candidates.csv и blind_candidates.csv."""
    merged = {}
    csv_files = [
        RESULTS_DIR / "blind_candidates.csv",
        RESULTS_DIR / "rechecked_candidates.csv",
        RESULTS_DIR / "deep_checked_candidates.csv",
    ]
    for fp in csv_files:
        if not fp.is_file():
            continue
        try:
            df = pd.read_csv(fp, on_bad_lines="skip")
            if df.empty:
                continue
            tcol = next((c for c in df.columns if c.lower() in ("tic_id", "tic", "target_id")), None)
            if not tcol:
                tcol = next((c for c in df.columns if "tic" in c.lower()), None)
            if not tcol:
                continue
            for _, r in df.iterrows():
                tic = normalize_tic(r.get(tcol, ""))
                if not tic:
                    continue
                if tic not in merged:
                    merged[tic] = {}
                for k, v in r.items():
                    if v is not None and not pd.isna(v) and str(v).strip() not in ("", "nan", "None"):
                        merged[tic][k] = v
        except Exception:
            continue
    return merged


def query_gaia_neighbors_for_tpf(tpf, ra_deg: float, dec_deg: float):
    """Запрашивает соседей Gaia DR3 вокруг цели и проецирует их в пиксельные координаты TPF."""
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return [], 0

    def _fetch_gaia():
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.gaia import Gaia

        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        Gaia.ROW_LIMIT = 40
        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        job = Gaia.cone_search_async(coord, radius=75.0 * u.arcsec)
        return job.get_results()

    try:
        tbl = run_with_timeout(_fetch_gaia, GAIA_QUERY_TIMEOUT_SEC)
    except Exception:
        return [], 0

    if tbl is None or len(tbl) == 0:
        return [], 0

    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        ras = np.array(tbl["ra"], dtype=float)
        decs = np.array(tbl["dec"], dtype=float)
        gmags = np.array(tbl["phot_g_mean_mag"], dtype=float)

        target_coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        src_coords = SkyCoord(ra=ras * u.deg, dec=decs * u.deg, frame="icrs")
        seps_arcsec = target_coord.separation(src_coords).arcsec

        target_mask = seps_arcsec < 3.0
        target_gmag = float(np.nanmin(gmags[target_mask])) if np.any(target_mask) else float(np.nanmin(gmags))

        wcs_obj = getattr(tpf, "wcs", None)
        if wcs_obj is None:
            return [], int(np.sum((seps_arcsec >= 2.5) & (seps_arcsec <= 21.0)))

        pix_x, pix_y = wcs_obj.world_to_pixel(src_coords)
        ny, nx = tpf.shape[1], tpf.shape[2]

        neighbors = []
        close_bright_count = 0
        for px, py, gm, sep in zip(pix_x, pix_y, gmags, seps_arcsec):
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            is_target = sep < 2.5
            dg = float(gm - target_gmag) if np.isfinite(gm) else 99.0
            if (not is_target) and sep <= 21.0 and dg <= 4.5:
                close_bright_count += 1
            if -0.6 <= px <= (nx - 0.4) and -0.6 <= py <= (ny - 0.4):
                neighbors.append({
                    "x": float(px),
                    "y": float(py),
                    "gmag": float(gm) if np.isfinite(gm) else 18.0,
                    "sep_arcsec": float(sep),
                    "delta_g": dg,
                    "is_target": is_target,
                })
        return neighbors, close_bright_count
    except Exception:
        return [], 0


def save_centroid_plot(
    tic_id: str,
    img_out,
    diff_img,
    snr_img,
    aperture_mask,
    gaia_neighbors: list,
    star_xy,
    tr_xy,
    shift_px: float,
    verdict: str,
    used_sectors: int,
    sector_num: int,
) -> str:
    plot_path = PLOTS_DIR / f"TIC_{tic_id}_centroid.png"
    try:
        fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.5), dpi=120)
        shift_arcsec = shift_px * TESS_PIXEL_ARCSEC
        status_color = "#10b981" if verdict == "ON-TARGET" else "#ef4444"
        fig.suptitle(
            f'EXOAI HUNTER v4.0.2 TPF 4-Panel Centroid: TIC {tic_id} (S{sector_num}) | {verdict} | Shift: {shift_px:.3f} px ({shift_arcsec:.1f}") | Sectors: {used_sectors}',
            fontsize=11,
            fontweight="bold",
            color=status_color,
        )

        x_star, y_star = star_xy
        x_tr, y_tr = tr_xy
        ny, nx = img_out.shape

        # Panel 1: Out-of-Transit Median + TESS Pipeline Aperture
        im0 = axes[0].imshow(img_out, origin="lower", cmap="viridis")
        if aperture_mask is not None and aperture_mask.shape == img_out.shape:
            for r in range(ny):
                for c in range(nx):
                    if aperture_mask[r, c]:
                        rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#38bdf8", lw=1.3, alpha=0.85)
                        axes[0].add_patch(rect)
        axes[0].scatter([x_star], [y_star], marker="+", s=160, c="white", lw=2, label="Target Star")
        axes[0].set_title("1. Out-of-Transit + Aperture", fontsize=9.5)
        axes[0].set_xlabel("Pixel X", fontsize=8.5)
        axes[0].set_ylabel("Pixel Y", fontsize=8.5)
        axes[0].legend(loc="upper right", fontsize=7.5)
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        # Panel 2: Difference Image (Out - In)
        im1 = axes[1].imshow(diff_img, origin="lower", cmap="magma")
        axes[1].scatter([x_star], [y_star], marker="+", s=170, c="cyan", lw=2.2, label=f"Star ({x_star:.2f}, {y_star:.2f})")
        axes[1].scatter([x_tr], [y_tr], marker="x", s=140, c="lime", lw=2.2, label=f"Transit ({x_tr:.2f}, {y_tr:.2f})")
        axes[1].plot([x_star, x_tr], [y_star, y_tr], color="white", ls="--", lw=1.2)
        axes[1].set_title(f"2. Difference (Out - In) | d={shift_px:.3f}px", fontsize=9.5)
        axes[1].set_xlabel("Pixel X", fontsize=8.5)
        axes[1].legend(loc="upper right", fontsize=7.2)
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # Panel 3: Pixel-by-Pixel Transit SNR
        vmax_snr = max(3.0, float(np.nanpercentile(snr_img, 99)))
        im2 = axes[2].imshow(snr_img, origin="lower", cmap="inferno", vmin=0.0, vmax=vmax_snr)
        axes[2].scatter([x_star], [y_star], marker="+", s=160, c="cyan", lw=2.0)
        axes[2].scatter([x_tr], [y_tr], marker="x", s=130, c="lime", lw=2.0)
        axes[2].set_title(f"3. Pixel Transit SNR (max={np.nanmax(snr_img):.1f}σ)", fontsize=9.5)
        axes[2].set_xlabel("Pixel X", fontsize=8.5)
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # Panel 4: Gaia DR3 Field Overlay
        im3 = axes[3].imshow(np.log10(np.clip(img_out, 1.0, None)), origin="lower", cmap="cividis")
        target_plotted = False
        blend_plotted = False
        faint_plotted = False
        for nb in gaia_neighbors:
            sz = np.clip((19.0 - nb["gmag"]) * 18.0, 25.0, 220.0)
            if nb["is_target"]:
                axes[3].scatter(
                    [nb["x"]], [nb["y"]], marker="*", s=210, c="#22c55e", edgecolors="black", lw=0.9, zorder=6,
                    label=None if target_plotted else f"TIC Target (G={nb['gmag']:.1f})",
                )
                target_plotted = True
            elif nb["sep_arcsec"] <= 21.0 and nb["delta_g"] <= 4.5:
                axes[3].scatter(
                    [nb["x"]], [nb["y"]], marker="o", s=sz, facecolors="none", edgecolors="#ef4444", lw=2.0, zorder=5,
                    label=None if blend_plotted else 'Gaia <21" Bright Blend',
                )
                blend_plotted = True
            else:
                axes[3].scatter(
                    [nb["x"]], [nb["y"]], marker="o", s=sz * 0.7, facecolors="none", edgecolors="#f59e0b", lw=1.2, alpha=0.85, zorder=4,
                    label=None if faint_plotted else "Gaia DR3 Neighbors",
                )
                faint_plotted = True

        if not gaia_neighbors:
            axes[3].scatter([x_star], [y_star], marker="*", s=200, c="#22c55e", edgecolors="black", lw=0.9, label="TIC Target")

        axes[3].set_xlim(-0.5, nx - 0.5)
        axes[3].set_ylim(-0.5, ny - 0.5)
        axes[3].set_title(f"4. Gaia DR3 Overlay ({len(gaia_neighbors)} stars)", fontsize=9.5)
        axes[3].set_xlabel("Pixel X", fontsize=8.5)
        axes[3].legend(loc="upper right", fontsize=7.0)
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig(plot_path)
        plt.close(fig)
        return str(plot_path)
    except Exception:
        try:
            plt.close("all")
        except Exception:
            pass
        return ""


def build_submission_zip(row: dict, cent_status: str, shift_px, cent_plot_path: str) -> str:
    tic = normalize_tic(row.get("tic_id", ""))
    zip_name = f"TIC_{tic}_ExoFOP_Zooniverse_Pack.zip"
    zip_abs = ZIPS_DIR / zip_name
    zip_rel = f"results/submission_packs/{zip_name}"

    summary_txt = (
        f"EXOAI HUNTER v4.0.2 (CLARET-41) — ExoFOP-TESS & Zooniverse Submission Pack\n"
        f"==========================================================================\n"
        f"Target: TIC {tic}\n"
        f"Coordinates (ICRS): RA={row.get('ra')}, Dec={row.get('dec')} | Tmag={row.get('tmag')}\n"
        f"Ephemeris: Period={row.get('period')} d | T0={row.get('epoch')} BTJD | Duration={row.get('duration_hr')} hr\n"
        f"Deblended Photometry: Depth_obs={row.get('depth_obs_ppm')} ppm | TICv8 contratio={row.get('tic_contratio')} | Depth_true={row.get('depth_true_ppm')} ppm\n"
        f"Planet Radius: Rp_obs={row.get('rp_earth')} R_Earth | Rp_true={row.get('rp_true_earth')} R_Earth\n"
        f"Transit Shape: {row.get('transit_shape')} (T23/T14={row.get('t23_t14')}) | Odd/Even={row.get('odd_even_sigma')} sigma | Sec(0.5)={row.get('sec_eclipse_sigma')} sigma\n"
        f"TPF Pixel Centroid: {cent_status} (Offset={shift_px} px)\n"
        f"13-Catalog Cross-Check: {row.get('catalog_13_verdict')}\n"
        f"Modern Surveys: Gaia DR4={row.get('gaia_dr4_status')} | CHEOPS={row.get('cheops_status')} | PLATO PIC={row.get('plato_pic_status')} | NGTS={row.get('ngts_status')}\n"
        f"NASA Archive / TCE: {row.get('nasa_tce_status')} | Gaia NEB: {row.get('neb_risk')}\n"
        f"Deep Vetting Score: {row.get('deep_score')}/100\n"
        f"ExoFOP-TESS URL: https://exofop.ipac.caltech.edu/tess/target.php?id={tic}\n"
        f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}\n"
    )

    meta_json = json.dumps(
        {k: (None if pd.isna(v) else v) for k, v in row.items()},
        ensure_ascii=False,
        indent=2,
        default=str,
    )

    candidate_files = [
        RESULTS_DIR / f"TIC_{tic}_deep_check.png",
        PLOTS_DIR / f"TIC_{tic}_deep_check.png",
        RESULTS_DIR / f"TIC_{tic}_cards_EN.txt",
        Path(cent_plot_path) if cent_plot_path else None,
    ]

    try:
        with zipfile.ZipFile(zip_abs, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"TIC_{tic}_SUMMARY_EN.txt", summary_txt)
            zf.writestr(f"TIC_{tic}_registry_metadata.json", meta_json)
            added_names = set()
            for fp in candidate_files:
                if fp and fp.exists() and fp.name not in added_names:
                    zf.write(fp, arcname=fp.name)
                    added_names.add(fp.name)
        return zip_rel
    except Exception:
        return ""


def _search_tpf_sync(target_str: str):
    sr = lk.search_targetpixelfile(target_str, mission="TESS", author="SPOC")
    if sr is None or len(sr) == 0:
        sr = lk.search_targetpixelfile(target_str, mission="TESS")
    return sr


def _download_tpf_sync(search_item):
    return search_item.download(quality_bitmask="default")


def measure_tpf_centroid(tic_id: str, period: float, t0: float, duration_hr: float, ra_deg: float = np.nan, dec_deg: float = np.nan) -> dict:
    target_str = f"TIC {tic_id}"
    print(f"  [CENTROID] Скачивание TPF для {target_str} (P={period:.5f} сут, T0={t0:.4f}, dur={duration_hr:.2f} ч, timeout={int(TPF_NETWORK_TIMEOUT_SEC)}s)...", flush=True)
    try:
        search = run_with_timeout(_search_tpf_sync, TPF_NETWORK_TIMEOUT_SEC, target_str)
    except FuturesTimeoutError:
        print(f"  [TIMEOUT] Поиск TPF для {target_str} превысил {int(TPF_NETWORK_TIMEOUT_SEC)}с — автопропуск.", flush=True)
        return {"tic_id": tic_id, "status": "TIMEOUT_35S", "shift_px": np.nan, "gaia_blends_21": 0, "sectors": 0, "frames": 0, "plot_path": "", "note": "MAST search timeout 35s"}
    except Exception as e:
        return {"tic_id": tic_id, "status": "SEARCH_ERR", "shift_px": np.nan, "gaia_blends_21": 0, "sectors": 0, "frames": 0, "plot_path": "", "note": str(e)}

    if search is None or len(search) == 0:
        return {"tic_id": tic_id, "status": "NO_TPF", "shift_px": np.nan, "gaia_blends_21": 0, "sectors": 0, "frames": 0, "plot_path": "", "note": "TPF отсутствует"}

    selected = search[-MAX_SECTORS:]
    shifts = []
    sector_snapshots = []
    used_sectors = 0
    total_frames = 0
    timed_out_sectors = 0
    dur_days = max(0.02, float(duration_hr) / 24.0)
    per_sector_budget = max(500, MAX_TPF_FRAMES // max(1, len(selected)))

    for item in selected:
        if total_frames >= MAX_TPF_FRAMES:
            break
        try:
            tpf = run_with_timeout(_download_tpf_sync, TPF_NETWORK_TIMEOUT_SEC, item)
            if tpf is None:
                continue

            flux = np.nan_to_num(tpf.flux.value, nan=0.0)
            time_arr = tpf.time.value

            phase = ((time_arr - t0 + 0.5 * period) % period) - 0.5 * period
            in_mask = np.abs(phase) <= (0.5 * dur_days)
            out_mask = (np.abs(phase) > (1.2 * dur_days)) & (np.abs(phase) < (3.0 * dur_days))

            in_idx = np.where(in_mask)[0]
            out_idx = np.where(out_mask)[0]

            if len(in_idx) < 4 or len(out_idx) < 10:
                continue

            max_out_keep = max(50, per_sector_budget - len(in_idx))
            if len(out_idx) > max_out_keep:
                step = int(np.ceil(len(out_idx) / max_out_keep))
                out_idx = out_idx[::step]

            total_frames += len(in_idx) + len(out_idx)
            used_sectors += 1

            img_out = np.nanmedian(flux[out_idx], axis=0)
            img_in = np.nanmedian(flux[in_idx], axis=0)
            diff_img = np.clip(img_out - img_in, 0, None)

            std_out = np.nanstd(flux[out_idx], axis=0) / np.sqrt(max(1, len(out_idx)))
            std_in = np.nanstd(flux[in_idx], axis=0) / np.sqrt(max(1, len(in_idx)))
            noise_img = np.hypot(std_out, std_in)
            snr_img = np.where(noise_img > 0, diff_img / noise_img, 0.0)

            if np.sum(diff_img) <= 0 or np.sum(img_out) <= 0:
                continue

            ap_mask = getattr(tpf, "pipeline_mask", None)
            if ap_mask is not None and ap_mask.shape == img_out.shape and np.any(ap_mask):
                w_star = np.where(ap_mask, np.clip(img_out, 0, None), 0.0)
                w_diff = np.where(ap_mask | (snr_img > 1.5), diff_img, 0.0)
                if np.sum(w_diff) <= 0:
                    w_diff = diff_img
            else:
                w_star = np.clip(img_out, 0, None)
                w_diff = diff_img

            if np.sum(w_star) <= 0:
                w_star = np.clip(img_out, 0, None)

            yy, xx = np.indices(img_out.shape)
            x_star = float(np.sum(xx * w_star) / np.sum(w_star))
            y_star = float(np.sum(yy * w_star) / np.sum(w_star))

            x_tr = float(np.sum(xx * w_diff) / np.sum(w_diff))
            y_tr = float(np.sum(yy * w_diff) / np.sum(w_diff))

            shift_px = float(np.hypot(x_tr - x_star, y_tr - y_star))
            sec_num = int(getattr(tpf, "sector", 0) or 0)
            tpf_ra = float(getattr(tpf, "ra", ra_deg) or ra_deg)
            tpf_dec = float(getattr(tpf, "dec", dec_deg) or dec_deg)

            shifts.append(shift_px)
            sector_snapshots.append((shift_px, img_out, diff_img, snr_img, ap_mask, tpf, tpf_ra, tpf_dec, (x_star, y_star), (x_tr, y_tr), sec_num))
        except FuturesTimeoutError:
            timed_out_sectors += 1
            print(f"  [TIMEOUT] Сектор TPF для {target_str} превысил {int(TPF_NETWORK_TIMEOUT_SEC)}с — автопропуск сектора.", flush=True)
            continue
        except Exception:
            continue
        finally:
            cleanup_tpf_cache()

    if not shifts:
        if timed_out_sectors > 0:
            return {
                "tic_id": tic_id,
                "status": "TIMEOUT_35S",
                "shift_px": np.nan,
                "gaia_blends_21": 0,
                "sectors": 0,
                "frames": 0,
                "plot_path": "",
                "note": f"Таймаут 35с на {timed_out_sectors} сект.",
            }
        return {
            "tic_id": tic_id,
            "status": "LOW_SNR_TPF",
            "shift_px": np.nan,
            "gaia_blends_21": 0,
            "sectors": used_sectors,
            "frames": total_frames,
            "plot_path": "",
            "note": "Мало точек в транзите",
        }

    med_shift = float(np.median(shifts))
    verdict = "ON-TARGET" if med_shift <= OFFSET_THRESHOLD_PX else "OFF-TARGET_BLEND"

    sector_snapshots.sort(key=lambda s: abs(s[0] - med_shift))
    _, best_out, best_diff, best_snr, best_ap, best_tpf, best_ra, best_dec, best_star_xy, best_tr_xy, best_sec = sector_snapshots[0]

    gaia_neighbors, gaia_blends_21 = query_gaia_neighbors_for_tpf(best_tpf, best_ra, best_dec)

    plot_path = save_centroid_plot(
        tic_id,
        best_out,
        best_diff,
        best_snr,
        best_ap,
        gaia_neighbors,
        best_star_xy,
        best_tr_xy,
        med_shift,
        verdict,
        used_sectors,
        best_sec,
    )

    return {
        "tic_id": tic_id,
        "status": verdict,
        "shift_px": round(med_shift, 4),
        "gaia_blends_21": gaia_blends_21,
        "sectors": used_sectors,
        "frames": total_frames,
        "plot_path": plot_path,
        "note": f'Порог {OFFSET_THRESHOLD_PX} px | Gaia<21": {gaia_blends_21}',
    }


def _fetch_ephemeris_from_toi_if_missing(tic_id: str, per: float, t0: float, dur: float, ra: float, dec: float):
    """Если одиночный TIC запущен без записи в CSV, подтянет эфемериды из таблицы TOI NASA."""
    if per > 0 and t0 > 0 and dur > 0 and np.isfinite(ra) and np.isfinite(dec):
        return per, t0, dur, ra, dec

    def _query_toi():
        from astroquery.nasa_exoplanet_archive import NasaExoplanetArchive
        return NasaExoplanetArchive.query_criteria(
            table="toi",
            select="tid,pl_orbper,pl_tranmid,pl_trandurh,ra,dec",
            where=f"tid={int(tic_id)}",
        )

    try:
        tbl = run_with_timeout(_query_toi, 15.0)
        if tbl is not None and len(tbl) > 0:
            r0 = tbl[0]
            if per <= 0 and np.isfinite(float(r0["pl_orbper"])):
                per = float(r0["pl_orbper"])
            if t0 <= 0 and np.isfinite(float(r0["pl_tranmid"])):
                t0 = float(r0["pl_tranmid"]) - 2457000.0
            if dur <= 0 and np.isfinite(float(r0["pl_trandurh"])):
                dur = float(r0["pl_trandurh"])
            if not np.isfinite(ra) and np.isfinite(float(r0["ra"])):
                ra = float(r0["ra"])
            if not np.isfinite(dec) and np.isfinite(float(r0["dec"])):
                dec = float(r0["dec"])
    except Exception:
        pass

    return (
        per if per > 0 else 3.5,
        t0 if t0 > 0 else 2000.0,
        dur if dur > 0 else 2.5,
        ra,
        dec,
    )


def _extract_ephemeris(row: dict):
    def fval(keys, default):
        for k in keys:
            if k in row and pd.notna(row[k]) and str(row[k]).strip() != "":
                try:
                    v = float(row[k])
                    if np.isfinite(v) and v != 0:
                        return v
                except (ValueError, TypeError):
                    pass
        return default

    per = fval(["period", "Period", "P", "period_days", "pl_orbper"], -1.0)
    t0 = fval(["epoch", "t0", "T0", "epoch_btjd", "transit_time"], -1.0)
    dur = fval(["duration_hr", "duration_hours", "dur_hr", "duration"], -1.0)
    ra = fval(["ra", "RA"], np.nan)
    dec = fval(["dec", "Dec"], np.nan)
    return per, t0, dur, ra, dec


def process_target(row: dict, idx: int, total: int, force: bool = False, cli_overrides: dict = None) -> dict:
    clean_id = normalize_tic(row.get("tic_id", row.get("TIC", "")))
    emit_progress(idx, total, clean_id, "CentroidTPF")
    print("==================================================================", flush=True)
    print(f"[{idx}/{total}] CENTROID TPF v4.0.2 -> TIC {clean_id}", flush=True)

    if not force:
        skip_reg, reg_row = is_already_verified(clean_id, stage="centroid")
        if skip_reg:
            print(f"  [РЕЕСТР] TIC {clean_id} уже прошёл центроид ({reg_row.get('centroid_status')}) — пропуск.", flush=True)
            return {
                "tic_id": clean_id,
                "status": reg_row.get("centroid_status", ""),
                "shift_px": reg_row.get("centroid_shift_px", ""),
                "gaia_blends_21": reg_row.get("gaia_neighbors_21arcsec", 0),
                "sectors": 0,
                "frames": 0,
                "plot_path": "",
                "note": "Из verified_registry.csv",
            }

    per, t0, dur, ra, dec = _extract_ephemeris(row)
    if cli_overrides:
        if cli_overrides.get("period") is not None:
            per = float(cli_overrides["period"])
        if cli_overrides.get("epoch") is not None:
            t0 = float(cli_overrides["epoch"])
        if cli_overrides.get("duration") is not None:
            dur = float(cli_overrides["duration"])

    per, t0, dur, ra, dec = _fetch_ephemeris_from_toi_if_missing(clean_id, per, t0, dur, ra, dec)
    res = measure_tpf_centroid(clean_id, per, t0, dur, ra_deg=ra, dec_deg=dec)
    c_status = res["status"]
    shift_px = res["shift_px"]

    try:
        deep_score = float(row.get("deep_score", 0) or 0)
    except Exception:
        deep_score = 0.0

    final_v = str(row.get("final_verdict", "") or "")
    zip_rel = ""

    if c_status == "ON-TARGET" and deep_score >= 75.0 and "KNOWN" not in str(row.get("nasa_tce_status", "")):
        final_v = "GOLD_CANDIDATE_ON_TARGET"
        zip_rel = build_submission_zip(row, c_status, shift_px, res.get("plot_path", ""))
    elif c_status == "OFF-TARGET_BLEND":
        final_v = "REJECTED_NEB_OFF_TARGET"
    elif c_status == "ON-TARGET":
        final_v = "ON_TARGET_CANDIDATE"
        zip_rel = build_submission_zip(row, c_status, shift_px, res.get("plot_path", ""))

    reg_update = {
        "tic_id": clean_id,
        "session_id": SESSION_ID,
        "period": round(per, 6),
        "epoch": round(t0, 5),
        "duration_hr": round(dur, 3),
        "centroid_status": c_status,
        "centroid_shift_px": "" if pd.isna(shift_px) else shift_px,
        "gaia_neighbors_21arcsec": res.get("gaia_blends_21", 0),
        "final_verdict": final_v if final_v else row.get("final_verdict", ""),
    }
    if np.isfinite(ra):
        reg_update["ra"] = round(ra, 6)
    if np.isfinite(dec):
        reg_update["dec"] = round(dec, 6)
    if zip_rel:
        reg_update["zip_pack_path"] = zip_rel

    upsert_registry_row(reg_update)
    print(f'  >>> ИТОГ TIC {clean_id}: {c_status} | сдвиг={shift_px} px | Gaia<21": {res.get("gaia_blends_21", 0)} | Вердикт: {reg_update["final_verdict"]} | ZIP: {zip_rel or "—"}', flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0.2 TPF Centroid Check (35s Timeout + 4-Panel Gaia DR3)")
    parser.add_argument("--tic", type=str, default=None, help="Проверить конкретный TIC ID")
    parser.add_argument("--period", type=float, default=None, help="Явно задать период (сут)")
    parser.add_argument("--epoch", type=float, default=None, help="Явно задать эпоху транзита T0 (BTJD)")
    parser.add_argument("--duration", type=float, default=None, help="Явно задать длительность транзита (часы)")
    parser.add_argument("--only-new", action="store_true", help="Проверять только цели текущего сеанса")
    parser.add_argument("--min-score", type=float, default=55.0, help="Минимальный Deep Score из реестра")
    parser.add_argument("--force", action="store_true", help="Перепроверить даже уже проверенные цели")
    args = parser.parse_args()

    reg = load_registry()
    fallback_map = load_fallback_ephemeris_map()

    if args.tic:
        clean_id = normalize_tic(args.tic)
        row = {}
        if clean_id in fallback_map:
            row.update(fallback_map[clean_id])
        if not reg.empty:
            match = reg[reg["tic_id"] == clean_id]
            if not match.empty:
                for k, v in match.iloc[-1].to_dict().items():
                    if v is not None and not pd.isna(v) and str(v).strip() not in ("", "nan", "None"):
                        row[k] = v
        row["tic_id"] = clean_id
        overrides = {"period": args.period, "epoch": args.epoch, "duration": args.duration}
        res = process_target(row, 1, 1, force=True, cli_overrides=overrides)
        out_df = pd.DataFrame([res])
        out_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8")
        out_df.rename(columns={"status": "centroid_status", "shift_px": "centroid_shift_px"}).to_csv(CHECKED_CSV, index=False, encoding="utf-8")
        return

    if reg.empty:
        print("[CENTROID] Реестр verified_registry.csv пуст — сначала запустите Deep Check.", flush=True)
        return

    df = reg.copy()
    if args.only_new and "status_scope" in df.columns:
        df = df[df["status_scope"] == "CURRENT_SESSION"]

    df["score_num"] = pd.to_numeric(df["deep_score"], errors="coerce").fillna(0.0)
    df = df[df["score_num"] >= args.min_score].reset_index(drop=True)

    if df.empty:
        print(f"[CENTROID] Нет кандидатов с Deep Score >= {args.min_score} для проверки центроида.", flush=True)
        return

    total = len(df)
    mode_str = "ТОЛЬКО НОВЫЕ СЕАНСА (--only-new)" if args.only_new else "ВСЕ ИЗ РЕЕСТРА"
    print(f"[CENTROID] Старт проверки центроидов v4.0.2 [{mode_str}] ({total} целей)...\n", flush=True)

    results = []
    for idx, row in df.iterrows():
        r_dict = row.to_dict()
        tid = normalize_tic(r_dict.get("tic_id", ""))
        if tid in fallback_map:
            for k, v in fallback_map[tid].items():
                if k not in r_dict or pd.isna(r_dict[k]) or str(r_dict[k]).strip() in ("", "nan", "None"):
                    r_dict[k] = v
        results.append(process_target(r_dict, idx + 1, total, force=args.force))

    if results:
        out_df = pd.DataFrame(results)
        out_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8")
        out_df.rename(columns={"status": "centroid_status", "shift_px": "centroid_shift_px"}).to_csv(CHECKED_CSV, index=False, encoding="utf-8")
    print("\n[CENTROID] Готово! Реестр results/verified_registry.csv обновлён.", flush=True)


if __name__ == "__main__":
    main()
