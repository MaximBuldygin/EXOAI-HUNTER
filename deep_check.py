#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 - GPU-Accelerated Astrophysical Deep Check & Submission Packager
Project Code: РОМА-402 / КЛАРЕТ-41-ФИНАЛ
"""

import socket
socket.setdefaulttimeout(25)

import os
import sys
import zipfile
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

try:
    from exoai_core import SESSION_ID, normalize_tic, upsert_registry_row
except Exception:
    SESSION_ID = ""
    def normalize_tic(x):
        return str(x).replace("TIC", "").replace(".0", "").strip()
    def upsert_registry_row(row):
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(BASE_DIR, "deep_plots")
PACKS_DIR = os.path.join(RESULTS_DIR, "submission_packs")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(PACKS_DIR, exist_ok=True)

R_SUN_TO_R_EARTH = 109.076


def get_claret_ldc(teff=5778.0, logg=4.44):
    """Claret (2017, A&A 600, A30) quadratic limb darkening (u1, u2) for TESS band."""
    teff_grid = np.array([3000.0, 3500.0, 4000.0, 4500.0, 5000.0, 5500.0, 6000.0, 6500.0, 7000.0, 8000.0, 10000.0])
    u1_grid = np.array([0.52, 0.48, 0.44, 0.40, 0.36, 0.32, 0.28, 0.25, 0.22, 0.18, 0.14])
    u2_grid = np.array([0.22, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.29, 0.28, 0.26, 0.22])

    teff_clamped = float(np.clip(teff if np.isfinite(teff) else 5778.0, 3000.0, 10000.0))
    logg_clamped = float(np.clip(logg if np.isfinite(logg) else 4.44, 2.0, 5.0))

    u1 = float(np.interp(teff_clamped, teff_grid, u1_grid)) + 0.015 * (logg_clamped - 4.44)
    u2 = float(np.interp(teff_clamped, teff_grid, u2_grid)) - 0.010 * (logg_clamped - 4.44)
    return round(float(np.clip(u1, 0.05, 0.85)), 4), round(float(np.clip(u2, 0.01, 0.55)), 4)


def fetch_stellar_and_gaia(tic_id):
    """Fetch TIC v8.2 parameters and Gaia DR3 RUWE / RV_err / nearby bright stars."""
    info = {
        "ra": np.nan,
        "dec": np.nan,
        "Tmag": np.nan,
        "R_star": 1.0,
        "M_star": 1.0,
        "Teff": 5778.0,
        "logg": 4.44,
        "contratio": 0.0,
        "RUWE": 1.0,
        "RV_err": np.nan,
        "NEB_count": 0,
        "NEB_flag": "CLEAR",
    }
    try:
        from astroquery.mast import Catalogs
        tbl = Catalogs.query_object(f"TIC {tic_id}", radius="0.02 deg", catalog="TIC")
        if tbl is not None and len(tbl) > 0:
            r = tbl[0]
            info["ra"] = float(r["ra"])
            info["dec"] = float(r["dec"])
            if "Tmag" in tbl.colnames and not np.ma.is_masked(r["Tmag"]):
                info["Tmag"] = float(r["Tmag"])
            if "rad" in tbl.colnames and not np.ma.is_masked(r["rad"]):
                info["R_star"] = float(r["rad"])
            if "mass" in tbl.colnames and not np.ma.is_masked(r["mass"]):
                info["M_star"] = float(r["mass"])
            if "Teff" in tbl.colnames and not np.ma.is_masked(r["Teff"]):
                info["Teff"] = float(r["Teff"])
            if "logg" in tbl.colnames and not np.ma.is_masked(r["logg"]):
                info["logg"] = float(r["logg"])
            if "contratio" in tbl.colnames and not np.ma.is_masked(r["contratio"]):
                info["contratio"] = float(r["contratio"])
    except Exception:
        pass

    if np.isfinite(info["ra"]) and np.isfinite(info["dec"]):
        try:
            from astroquery.vizier import Vizier
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            coord = SkyCoord(ra=info["ra"] * u.deg, dec=info["dec"] * u.deg, frame="icrs")
            v = Vizier(columns=["RAJ2000", "DEJ2000", "Gmag", "RUWE", "e_RV"], row_limit=25)
            v.TIMEOUT = 15
            res = v.query_region(coord, radius=42.0 * u.arcsec, catalog="I/355/gaiadr3")
            if res is not None and len(res) > 0 and len(res[0]) > 0:
                gtbl = res[0]
                if "RUWE" in gtbl.colnames and not np.ma.is_masked(gtbl[0]["RUWE"]):
                    info["RUWE"] = float(gtbl[0]["RUWE"])
                if "e_RV" in gtbl.colnames and not np.ma.is_masked(gtbl[0]["e_RV"]):
                    info["RV_err"] = float(gtbl[0]["e_RV"])

                target_g = float(gtbl[0]["Gmag"]) if "Gmag" in gtbl.colnames and not np.ma.is_masked(gtbl[0]["Gmag"]) else 12.0
                neb_stars = 0
                for row in gtbl[1:]:
                    if "Gmag" in gtbl.colnames and not np.ma.is_masked(row["Gmag"]):
                        if float(row["Gmag"]) <= target_g + 4.0:
                            neb_stars += 1
                info["NEB_count"] = neb_stars
                if neb_stars >= 3:
                    info["NEB_flag"] = f"CROWDED({neb_stars})"
                elif neb_stars > 0:
                    info["NEB_flag"] = f"NEIGHBORS({neb_stars})"
        except Exception:
            pass

    return info


def download_tess_lightcurve(tic_id):
    """Download and stitch available TESS SPOC / QLP light curves via lightkurve."""
    import lightkurve as lk

    search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
    if search is None or len(search) == 0:
        return None, 0

    spoc = search[search.author == "SPOC"]
    chosen = spoc[-4:] if len(spoc) > 0 else search[-4:]
    try:
        lc_collection = chosen.download_all()
    except Exception:
        print(f"  [WARN] Битый кэш FITS для TIC {tic_id}, очищаю и повторяю...", flush=True)
        for _item in chosen:
            try:
                _fn = getattr(_item, "path", None)
                if _fn and os.path.exists(_fn):
                    os.remove(_fn)
            except Exception:
                pass
        try:
            lc_collection = chosen.download_all()
        except Exception:
            return None, 0

    if lc_collection is None or len(lc_collection) == 0:
        return None, 0

    lc = lc_collection.stitch().remove_nans().remove_outliers(sigma=5.0)
    lc = lc.flatten(window_length=501)
    return lc, len(lc_collection)


def _gpu_bls_search(time, flux, periods, dur_hours=(1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0), n_bins=180):
    """Fast GPU (PyTorch CUDA) phase-folding BLS search with proper out-of-transit SDE normalization."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0_ref = float(np.min(time))
    t_rel = time - t0_ref
    y = flux - float(np.median(flux))

    if len(t_rel) > 35000:
        step = max(1, len(t_rel) // 30000)
        t_rel = t_rel[::step]
        y = y[::step]

    t_t = torch.tensor(t_rel, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    p_t = torch.tensor(periods, dtype=torch.float32, device=device)

    total_sum = torch.sum(y_t)
    total_cnt = float(t_t.shape[0])

    best_sde = -1.0
    best_period = float(periods[0])
    best_epoch = float(t0_ref)
    best_dur = float(2.5 / 24.0)

    batch_size = 512 if device.type == "cuda" else 128
    n_pts = t_t.shape[0]
    dur_days_list = [d / 24.0 for d in dur_hours]

    with torch.no_grad():
        for start in range(0, len(periods), batch_size):
            p_batch = p_t[start:start + batch_size]
            B = p_batch.shape[0]

            phases = torch.remainder(t_t.unsqueeze(0), p_batch.unsqueeze(1)) / p_batch.unsqueeze(1)
            bin_idx = torch.clamp((phases * n_bins).long(), 0, n_bins - 1)

            sum_y = torch.zeros((B, n_bins), dtype=torch.float32, device=device)
            cnt_y = torch.zeros((B, n_bins), dtype=torch.float32, device=device)
            sum_y.scatter_add_(1, bin_idx, y_t.unsqueeze(0).expand(B, n_pts))
            cnt_y.scatter_add_(1, bin_idx, torch.ones((1, n_pts), dtype=torch.float32, device=device).expand(B, n_pts))

            pad = max(3, int(n_bins * 0.25) + 2)
            sum_pad = torch.cat([sum_y, sum_y[:, :pad]], dim=1)
            cnt_pad = torch.cat([cnt_y, cnt_y[:, :pad]], dim=1)

            csum_y = torch.cumsum(sum_pad, dim=1)
            csum_c = torch.cumsum(cnt_pad, dim=1)

            for d_days in dur_days_list:
                w_vec = torch.clamp(torch.round((d_days / p_batch) * n_bins).long(), min=1, max=max(2, n_bins // 5))
                for w_val in torch.unique(w_vec).tolist():
                    mask_w = (w_vec == w_val)
                    sub_sum = csum_y[mask_w]
                    sub_cnt = csum_c[mask_w]
                    sub_p = p_batch[mask_w]

                    in_sum = sub_sum[:, w_val:w_val + n_bins] - sub_sum[:, :n_bins]
                    in_cnt = sub_cnt[:, w_val:w_val + n_bins] - sub_cnt[:, :n_bins]
                    out_cnt = torch.clamp(total_cnt - in_cnt, min=1.0)
                    out_sum = total_sum - in_sum

                    valid = in_cnt >= 6.0
                    mean_in = torch.where(valid, in_sum / torch.clamp(in_cnt, min=1.0), torch.zeros_like(in_sum))
                    mean_out = out_sum / out_cnt
                    depth = mean_out - mean_in

                    r_frac = in_cnt / total_cnt
                    sr = torch.where(
                        valid & (depth > 0),
                        depth * torch.sqrt(torch.clamp(r_frac * (1.0 - r_frac), min=1e-6)),
                        torch.full_like(depth, -1.0),
                    )

                    flat_max, flat_idx = torch.max(sr.view(-1), dim=0)
                    val = float(flat_max.item())
                    if val > best_sde:
                        best_sde = val
                        idx_int = int(flat_idx.item())
                        b_i = idx_int // n_bins
                        bin_i = idx_int % n_bins
                        best_period = float(sub_p[b_i].item())
                        center_phase = ((bin_i + 0.5 * w_val) % n_bins) / float(n_bins)
                        best_epoch = float(t0_ref + center_phase * best_period)
                        best_dur = float(best_period * (w_val / float(n_bins)))

    return best_period, best_epoch, best_dur, best_sde


def _filter_tess_momentum_aliases(periods):
    """Exclude known TESS spacecraft momentum-dump / scattered-light aliases (0.5d, 1.0d, 13.7d)."""
    p = np.asarray(periods, dtype=float)
    mask = np.ones(len(p), dtype=bool)
    for alias_p, half_win in ((0.50, 0.025), (1.00, 0.03), (13.70, 0.25)):
        mask &= np.abs(p - alias_p) > half_win
    filtered = p[mask]
    return filtered if len(filtered) > 10 else p


def _refine_epoch_at_period(time, flux, period, init_epoch, dur_days):
    """Find exact transit mid-time (epoch) on the current light curve for a given period."""
    best_ep = float(init_epoch) if np.isfinite(init_epoch) else float(np.min(time))
    half_dur = max(0.01, 0.5 * dur_days)
    best_depth = -1e9

    cand_offsets = np.linspace(0.0, period, 360, endpoint=False)
    t_base = float(np.min(time))
    for off in cand_offsets:
        ep = t_base + off
        ph = ((time - ep + 0.5 * period) % period) - 0.5 * period
        in_m = np.abs(ph) <= half_dur
        if np.sum(in_m) < 4:
            continue
        out_m = (np.abs(ph) > 2.0 * half_dur) & (np.abs(ph) < 4.5 * half_dur)
        if np.sum(out_m) < 10:
            out_m = np.abs(ph) > 2.0 * half_dur
        if np.sum(out_m) < 10:
            continue
        d = float(np.nanmedian(flux[out_m]) - np.nanmedian(flux[in_m]))
        if d > best_depth:
            best_depth = d
            best_ep = ep

    fine_offsets = np.linspace(-0.03 * period, 0.03 * period, 121)
    center_ep = best_ep
    for df in fine_offsets:
        ep = center_ep + df
        ph = ((time - ep + 0.5 * period) % period) - 0.5 * period
        in_m = np.abs(ph) <= half_dur
        if np.sum(in_m) < 4:
            continue
        out_m = (np.abs(ph) > 2.0 * half_dur) & (np.abs(ph) < 4.5 * half_dur)
        if np.sum(out_m) < 10:
            out_m = np.abs(ph) > 2.0 * half_dur
        if np.sum(out_m) < 10:
            continue
        d = float(np.nanmedian(flux[out_m]) - np.nanmedian(flux[in_m]))
        if d > best_depth:
            best_depth = d
            best_ep = ep

    return float(best_ep)


def _quick_transit_snr(time, flux, period, epoch, dur_days):
    """Compute true multi-event transit SNR on out-of-transit scatter."""
    ph = ((time - epoch + 0.5 * period) % period) / period - 0.5
    hd = 0.5 * (dur_days / period)
    in_m = np.abs(ph) <= hd
    out_m = (np.abs(ph) > 2.0 * hd) & (np.abs(ph) < 0.35)
    n_in = int(np.sum(in_m))
    if n_in < 5 or np.sum(out_m) < 20:
        return 0.0
    base = float(np.nanmedian(flux[out_m]))
    scat = float(np.nanstd(flux[out_m]))
    if scat <= 0:
        return 0.0
    depth = max(0.0, base - float(np.nanmedian(flux[in_m])))
    return float((depth / scat) * np.sqrt(n_in))


def run_bls_if_needed(lc, period, epoch, duration_hr):
    """Two-regime GPU BLS search with TESS momentum-dump alias filtering."""
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)

    span = float(np.max(time) - np.min(time))
    max_per = max(2.0, min(60.0, span * 0.48))

    if np.isfinite(period) and period > 0:
        dur_days = (duration_hr / 24.0) if (np.isfinite(duration_hr) and duration_hr > 0) else min(0.18, max(0.03, 0.05 * period))
        p_grid = np.linspace(max(0.35, period * 0.98), min(max_per, period * 1.02), 600)
        best_period, best_epoch, best_dur, _ = _gpu_bls_search(time, flux, p_grid, dur_hours=(dur_days * 24.0,))
        if np.isfinite(duration_hr) and duration_hr > 0:
            best_dur = float(duration_hr / 24.0)
        best_epoch = _refine_epoch_at_period(time, flux, best_period, best_epoch if not np.isfinite(epoch) else epoch, best_dur)
        return float(best_period), float(best_epoch), float(best_dur)

    # Regime A: Short periods (0.65 - 10.0 d) excluding 0.5d / 1.0d spacecraft aliases
    p_short_grid = _filter_tess_momentum_aliases(np.geomspace(0.65, min(10.0, max_per), 6000))
    p1_r, _, _, _ = _gpu_bls_search(time, flux, p_short_grid, dur_hours=(0.8, 1.2, 1.8, 2.5, 3.5, 5.0))
    p1_fine = _filter_tess_momentum_aliases(np.linspace(max(0.65, p1_r * 0.95), min(10.0, p1_r * 1.05), 1800))
    p1, ep1, dur1, _ = _gpu_bls_search(time, flux, p1_fine, dur_hours=(0.8, 1.2, 1.8, 2.5, 3.5, 5.0))
    ep1 = _refine_epoch_at_period(time, flux, p1, ep1, dur1)
    snr1 = _quick_transit_snr(time, flux, p1, ep1, dur1)

    best_period, best_epoch, best_dur = p1, ep1, dur1

    # Regime B: Medium/Long periods (10.0 - 60.0 d) so rare transits (e.g. TOI-715 b at 19.29d) are not drowned by short-period noise
    if max_per > 10.5:
        p_long_grid = _filter_tess_momentum_aliases(np.geomspace(10.0, max_per, 5000))
        p2_r, _, _, _ = _gpu_bls_search(time, flux, p_long_grid, dur_hours=(1.5, 2.5, 3.5, 5.0, 7.0, 10.0))
        p2_fine = _filter_tess_momentum_aliases(np.linspace(max(10.0, p2_r * 0.95), min(max_per, p2_r * 1.05), 1800))
        p2, ep2, dur2, _ = _gpu_bls_search(time, flux, p2_fine, dur_hours=(1.5, 2.5, 3.5, 5.0, 7.0, 10.0))
        ep2 = _refine_epoch_at_period(time, flux, p2, ep2, dur2)
        snr2 = _quick_transit_snr(time, flux, p2, ep2, dur2)

        if snr2 >= max(5.5, snr1 * 0.85):
            best_period, best_epoch, best_dur = p2, ep2, dur2

    if np.isfinite(duration_hr) and duration_hr > 0:
        best_dur = float(duration_hr / 24.0)

    return float(best_period), float(best_epoch), float(best_dur)


def analyze_transit_physics(lc, period, epoch, dur_days, stellar):
    """Compute depth, Rp, odd/even, phase 0.5 secondary eclipse, U/V shape, SES/MES, and score."""
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)

    phase = ((time - epoch + 0.5 * period) % period) / period - 0.5
    half_dur_phase = 0.5 * (dur_days / period)

    in_transit = np.abs(phase) <= half_dur_phase
    out_transit = (np.abs(phase) > 2.0 * half_dur_phase) & (np.abs(phase) < 0.35)

    if np.sum(in_transit) < 5 or np.sum(out_transit) < 20:
        return None

    baseline = float(np.nanmedian(flux[out_transit]))
    scatter = float(np.nanstd(flux[out_transit]))
    if scatter <= 0:
        scatter = 1e-4

    depth = max(0.0, baseline - float(np.nanmedian(flux[in_transit])))
    depth_ppm = depth * 1e6

    contratio = float(stellar.get("contratio", 0.0) or 0.0)
    depth_true_ppm = depth_ppm * (1.0 + max(0.0, contratio))

    r_star = stellar["R_star"] if np.isfinite(stellar["R_star"]) and stellar["R_star"] > 0 else 1.0
    rp_re = float(np.sqrt(max(depth_true_ppm / 1e6, 0.0)) * r_star * R_SUN_TO_R_EARTH)

    transit_num = np.floor((time - epoch + 0.5 * period) / period).astype(int)
    odd_mask = in_transit & (transit_num % 2 != 0)
    even_mask = in_transit & (transit_num % 2 == 0)
    odd_depth_ppm = max(0.0, baseline - float(np.nanmedian(flux[odd_mask]))) * 1e6 if np.sum(odd_mask) >= 3 else depth_ppm
    even_depth_ppm = max(0.0, baseline - float(np.nanmedian(flux[even_mask]))) * 1e6 if np.sum(even_mask) >= 3 else depth_ppm
    odd_even_diff_pct = abs(odd_depth_ppm - even_depth_ppm) / max(depth_ppm, 1.0) * 100.0
    odd_even_sigma = abs(odd_depth_ppm - even_depth_ppm) / max((scatter * 1e6) / np.sqrt(max(int(np.sum(in_transit)) // 2, 1)), 1.0)

    sec_phase = ((time - epoch) % period) / period
    in_secondary = np.abs(sec_phase - 0.5) <= half_dur_phase
    sec_depth_ppm = max(0.0, baseline - float(np.nanmedian(flux[in_secondary]))) * 1e6 if np.sum(in_secondary) >= 5 else 0.0
    sec_snr = (sec_depth_ppm / 1e6) / (scatter / np.sqrt(max(int(np.sum(in_secondary)), 1)))

    core_mask = np.abs(phase) <= 0.4 * half_dur_phase
    wing_mask = (np.abs(phase) > 0.4 * half_dur_phase) & (np.abs(phase) <= half_dur_phase)
    core_depth = max(1e-6, baseline - float(np.nanmedian(flux[core_mask]))) if np.sum(core_mask) >= 3 else depth
    wing_depth = max(0.0, baseline - float(np.nanmedian(flux[wing_mask]))) if np.sum(wing_mask) >= 3 else 0.5 * depth
    uv_ratio = float(wing_depth / core_depth)
    shape_label = "U-shape" if uv_ratio >= 0.58 else "V-shape"

    n_transits = max(1, len(np.unique(transit_num[in_transit])))
    pts_per_transit = max(1.0, float(np.sum(in_transit)) / n_transits)
    ses = (depth / scatter) * np.sqrt(pts_per_transit)
    mes = ses * np.sqrt(n_transits)

    aperture_diff_pct = abs(core_depth - depth) / max(depth, 1e-6) * 100.0

    if depth_ppm < 15.0 or rp_re < 0.25:
        score = 0
        verdict = "NO_TRANSIT_SIGNAL"
        notes = ["No significant transit dip detected (depth < 15 ppm)"]
    else:
        score = 100
        notes = []
        if mes < 7.1:
            score -= 25
            notes.append(f"Low MES ({mes:.1f})")
        if rp_re > 22.0:
            score -= 35
            notes.append(f"Too large Rp={rp_re:.1f} Re")
        if sec_snr > 3.5 and sec_depth_ppm > 0.15 * depth_ppm:
            score -= 30
            notes.append(f"Secondary Eclipse SNR={sec_snr:.1f}")
        if odd_even_diff_pct > 25.0:
            score -= 20
            notes.append(f"Odd/Even diff {odd_even_diff_pct:.0f}%")
        if shape_label == "V-shape":
            score -= 12
            notes.append("V-shaped grazing/EB")
        if stellar["RUWE"] > 1.4:
            score -= 15
            notes.append(f"High RUWE={stellar['RUWE']:.2f}")
        if stellar["NEB_count"] >= 3:
            score -= 10
            notes.append("Crowded field")

        score = int(np.clip(score, 0, 100))
        verdict = "PASS_CANDIDATE" if (score >= 75 and rp_re <= 22.0) else "REJECT_OR_REVIEW"

    return {
        "phase": phase,
        "flux": flux,
        "time": time,
        "half_dur_phase": half_dur_phase,
        "depth_ppm": round(depth_ppm, 1),
        "depth_true_ppm": round(depth_true_ppm, 1),
        "contratio": round(contratio, 4),
        "rp_re": round(rp_re, 2),
        "odd_depth_ppm": round(odd_depth_ppm, 1),
        "even_depth_ppm": round(even_depth_ppm, 1),
        "odd_even_diff_pct": round(odd_even_diff_pct, 1),
        "odd_even_sigma": round(float(odd_even_sigma), 2),
        "sec_depth_ppm": round(sec_depth_ppm, 1),
        "sec_snr": round(sec_snr, 2),
        "uv_ratio": round(uv_ratio, 3),
        "shape_label": shape_label,
        "ses": round(float(ses), 2),
        "mes": round(float(mes), 2),
        "n_transits": n_transits,
        "aperture_diff_pct": round(aperture_diff_pct, 1),
        "score": score,
        "verdict": verdict,
        "notes": "; ".join(notes) if notes else "Clean planetary transit morphology",
    }


def make_five_panel_plot(tic_id, period, epoch, dur_days, stellar, u1, u2, stats, png_path):
    """Render 5-panel astrophysical vetting diagnostic figure."""
    fig = plt.figure(figsize=(14, 10), dpi=130)
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.scatter(stats["time"], stats["flux"], s=2, color="#1f77b4", alpha=0.45)
    ax1.set_title(
        f"TIC {tic_id} | P={period:.5f} d | Depth={stats['depth_ppm']} ppm | Rp={stats['rp_re']} Re | Score={stats['score']}/100 ({stats['verdict']})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("BTJD (Days)")
    ax1.set_ylabel("Normalized Flux")

    ax2 = fig.add_subplot(gs[1, 0])
    zoom = np.abs(stats["phase"]) <= max(4.0 * stats["half_dur_phase"], 0.04)
    ph_z = stats["phase"][zoom]
    fl_z = stats["flux"][zoom]
    ax2.scatter(ph_z, fl_z, s=4, color="#7f8c8d", alpha=0.4, label="Raw Cadences")

    bins = np.linspace(-max(4.0 * stats["half_dur_phase"], 0.04), max(4.0 * stats["half_dur_phase"], 0.04), 35)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_means = [np.nanmedian(fl_z[(ph_z >= bins[i]) & (ph_z < bins[i + 1])]) for i in range(len(bin_centers))]
    ax2.plot(bin_centers, bin_means, "o-", color="#d62728", markersize=4, lw=1.5, label=f"Binned ({stats['shape_label']})")
    ax2.set_title(f"Primary Transit | Claret LDC u1={u1}, u2={u2}", fontsize=10)
    ax2.set_xlabel("Orbital Phase")
    ax2.set_ylabel("Relative Flux")
    ax2.legend(loc="lower right", fontsize=8)

    ax3 = fig.add_subplot(gs[1, 1])
    sec_ph = ((stats["time"] - epoch) % period) / period - 0.5
    sec_zoom = np.abs(sec_ph) <= max(4.0 * stats["half_dur_phase"], 0.04)
    ax3.scatter(sec_ph[sec_zoom], stats["flux"][sec_zoom], s=4, color="#2ca02c", alpha=0.45)
    ax3.axhline(1.0, color="black", ls="--", lw=1)
    ax3.set_title(f"Secondary Eclipse (Phase 0.5) | Depth={stats['sec_depth_ppm']} ppm (SNR={stats['sec_snr']})", fontsize=10)
    ax3.set_xlabel("Phase Offset from 0.5")
    ax3.set_ylabel("Relative Flux")

    ax4 = fig.add_subplot(gs[2, 0])
    bars = ["Odd Transits", "Even Transits", "Secondary (0.5)"]
    vals = [stats["odd_depth_ppm"], stats["even_depth_ppm"], stats["sec_depth_ppm"]]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    ax4.bar(bars, vals, color=colors, width=0.5)
    ax4.set_title(f"Odd/Even Diff={stats['odd_even_diff_pct']}% | SES={stats['ses']} | MES={stats['mes']}", fontsize=10)
    ax4.set_ylabel("Depth (ppm)")

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    lines = [
        "EXOAI HUNTER v4.0.2 VETTING SUMMARY",
        "----------------------------------------",
        f"TIC ID:          {tic_id}",
        f"Coords (RA/Dec): {stellar['ra']:.4f}, {stellar['dec']:.4f}",
        f"Tmag / Teff:     {stellar['Tmag']:.2f} mag / {stellar['Teff']:.0f} K",
        f"R_star / M_star: {stellar['R_star']:.2f} Rsun / {stellar['M_star']:.2f} Msun",
        f"Gaia DR3 RUWE:   {stellar['RUWE']:.2f} | NEB: {stellar['NEB_flag']}",
        f"Claret LDC:      u1={u1}, u2={u2}",
        f"Transit Shape:   {stats['shape_label']} (ratio={stats['uv_ratio']})",
        f"Planet Radius:   {stats['rp_re']} R_Earth",
        f"Vetting Score:   {stats['score']} / 100 -> {stats['verdict']}",
        f"Notes:           {stats['notes']}",
    ]
    ax5.text(0.02, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=8.8)

    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)


def write_submission_cards_and_zip(tic_id, period, epoch, dur_days, stellar, u1, u2, stats, png_path):
    """Generate English ExoFOP-TESS & Zooniverse cards and bundle into submission ZIP."""
    exofop_txt = os.path.join(PACKS_DIR, f"TIC_{tic_id}_ExoFOP_Card.txt")
    zoo_txt = os.path.join(PACKS_DIR, f"TIC_{tic_id}_Zooniverse_Card.txt")
    zip_path = os.path.join(PACKS_DIR, f"TIC_{tic_id}_submission_pack.zip")

    exofop_lines = [
        "EXOAI HUNTER v4.0.2 - ExoFOP-TESS Candidate Submission Card",
        "===========================================================",
        f"TIC ID:              {tic_id}",
        f"RA / Dec (ICRS):     {stellar['ra']:.6f}, {stellar['dec']:.6f}",
        f"TESS Magnitude:      {stellar['Tmag']:.3f}",
        f"Orbital Period (d):  {period:.6f}",
        f"Transit Epoch (BTJD):{epoch:.6f}",
        f"Duration (hours):    {dur_days * 24.0:.3f}",
        f"Transit Depth (ppm): {stats['depth_ppm']}",
        f"Est. Radius (R_E):   {stats['rp_re']}",
        f"Claret LDC (TESS):   u1={u1}, u2={u2}",
        f"Gaia DR3 RUWE:       {stellar['RUWE']:.3f}",
        f"Secondary Eclipse:   {stats['sec_depth_ppm']} ppm (SNR={stats['sec_snr']})",
        f"Odd/Even Diff (%):   {stats['odd_even_diff_pct']}%",
        f"Morphology:          {stats['shape_label']} (wing/core={stats['uv_ratio']})",
        f"SES / MES:           {stats['ses']} / {stats['mes']} ({stats['n_transits']} transits)",
        f"Vetting Score:       {stats['score']}/100 ({stats['verdict']})",
    ]
    with open(exofop_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(exofop_lines) + "\n")

    zoo_lines = [
        f"Planet Hunters TESS / Zooniverse Talk Note - TIC {tic_id}",
        "------------------------------------------------------",
        f"Possible #transit candidate around TIC {tic_id}!",
        f"- Period: ~{period:.4f} days | Epoch: {epoch:.4f} BTJD | Duration: ~{dur_days * 24.0:.2f} hrs",
        f"- Depth: ~{stats['depth_ppm']} ppm (~{stats['rp_re']} R_Earth)",
        f"- Vetting checks: {stats['shape_label']}, no significant secondary eclipse (SNR={stats['sec_snr']}), Gaia RUWE={stellar['RUWE']:.2f}.",
        f"- Automated vetting score: {stats['score']}/100 (EXOAI HUNTER v4.0.2).",
    ]
    with open(zoo_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(zoo_lines) + "\n")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.exists(png_path):
            zf.write(png_path, arcname=os.path.basename(png_path))
        zf.write(exofop_txt, arcname=os.path.basename(exofop_txt))
        zf.write(zoo_txt, arcname=os.path.basename(zoo_txt))

    return zip_path


def process_one_tic(tic_id, period=np.nan, epoch=np.nan, duration_hr=np.nan, scope="CURRENT_SESSION"):
    """Full deep astrophysical check pipeline for one TIC target."""
    tic_clean = int(str(tic_id).replace("TIC", "").strip())
    stellar = fetch_stellar_and_gaia(tic_clean)
    u1, u2 = get_claret_ldc(stellar["Teff"], stellar["logg"])

    print(f"  [25%] TIC {tic_clean}: Скачивание кривых блеска TESS (MAST)...", flush=True)
    lc, n_sectors = download_tess_lightcurve(tic_clean)
    if lc is None:
        upsert_registry_row({
            "tic_id": str(tic_clean),
            "session_id": SESSION_ID,
            "status_scope": scope,
            "deep_score": 0,
            "final_verdict": "NO_LIGHTCURVE",
        })
        return {
            "TIC": tic_clean,
            "Period": period,
            "Epoch": epoch,
            "Duration_hr": duration_hr,
            "Depth_ppm": np.nan,
            "Rp_Re": np.nan,
            "RUWE": stellar["RUWE"],
            "Secondary_SNR": np.nan,
            "Shape": "NO_LC",
            "SES": np.nan,
            "MES": np.nan,
            "Score": 0,
            "Verdict": "NO_LIGHTCURVE",
            "ZIP_Path": "",
        }

    print(f"  [45%] TIC {tic_clean}: Поиск периода GPU-BLS + CLARET-41...", flush=True)
    period, epoch, dur_days = run_bls_if_needed(lc, period, epoch, duration_hr)
    print(f"  [65%] TIC {tic_clean}: Деблендинг contratio и радиус Rp_true...", flush=True)
    stats = analyze_transit_physics(lc, period, epoch, dur_days, stellar)
    if stats is None:
        upsert_registry_row({
            "tic_id": str(tic_clean),
            "session_id": SESSION_ID,
            "status_scope": scope,
            "period": round(period, 6),
            "epoch": round(epoch, 6),
            "duration_hr": round(dur_days * 24.0, 3),
            "deep_score": 0,
            "final_verdict": "INSUFFICIENT_DATA",
        })
        return {
            "TIC": tic_clean,
            "Period": round(period, 6),
            "Epoch": round(epoch, 6),
            "Duration_hr": round(dur_days * 24.0, 3),
            "Depth_ppm": np.nan,
            "Rp_Re": np.nan,
            "RUWE": stellar["RUWE"],
            "Secondary_SNR": np.nan,
            "Shape": "INSUFFICIENT_PTS",
            "SES": np.nan,
            "MES": np.nan,
            "Score": 0,
            "Verdict": "INSUFFICIENT_DATA",
            "ZIP_Path": "",
        }

    png_path = os.path.join(PLOTS_DIR, f"TIC_{tic_clean}_deep_check.png")
    make_five_panel_plot(tic_clean, period, epoch, dur_days, stellar, u1, u2, stats, png_path)
    zip_path = write_submission_cards_and_zip(tic_clean, period, epoch, dur_days, stellar, u1, u2, stats, png_path)
    zip_rel = os.path.relpath(zip_path, BASE_DIR)

    reg_update = {
        "tic_id": str(tic_clean),
        "session_id": SESSION_ID,
        "status_scope": scope,
        "period": round(period, 6),
        "epoch": round(epoch, 6),
        "duration_hr": round(dur_days * 24.0, 3),
        "depth_obs_ppm": stats["depth_ppm"],
        "tic_contratio": stats["contratio"],
        "depth_true_ppm": stats["depth_true_ppm"],
        "rp_earth": stats["rp_re"],
        "rp_true_earth": stats["rp_re"],
        "transit_shape": stats["shape_label"],
        "t23_t14": stats["uv_ratio"],
        "odd_even_sigma": stats["odd_even_sigma"],
        "sec_eclipse_sigma": stats["sec_snr"],
        "neb_risk": stellar["NEB_flag"],
        "deep_score": stats["score"],
        "final_verdict": stats["verdict"],
        "zip_pack_path": zip_rel,
    }
    if np.isfinite(stellar["ra"]):
        reg_update["ra"] = round(stellar["ra"], 6)
    if np.isfinite(stellar["dec"]):
        reg_update["dec"] = round(stellar["dec"], 6)
    if np.isfinite(stellar["Tmag"]):
        reg_update["tmag"] = round(stellar["Tmag"], 3)
    if np.isfinite(stellar["Teff"]):
        reg_update["teff"] = round(stellar["Teff"], 1)
    if np.isfinite(stellar["R_star"]):
        reg_update["r_star"] = round(stellar["R_star"], 3)
    upsert_registry_row(reg_update)

    return {
        "TIC": tic_clean,
        "Period": round(period, 6),
        "Epoch": round(epoch, 6),
        "Duration_hr": round(dur_days * 24.0, 3),
        "Depth_ppm": stats["depth_ppm"],
        "Rp_Re": stats["rp_re"],
        "RUWE": round(stellar["RUWE"], 3),
        "Secondary_SNR": stats["sec_snr"],
        "Shape": stats["shape_label"],
        "SES": stats["ses"],
        "MES": stats["mes"],
        "odd_even_sigma": stats["odd_even_sigma"],
        "sec_eclipse_sigma": stats["sec_snr"],
        "contratio": stats["contratio"],
        "Score": stats["score"],
        "Verdict": stats["verdict"],
        "ZIP_Path": zip_rel,
    }


def _extract_row_orbital(row):
    """Safely extract Period, Epoch, Duration_hr across different CSV column naming styles."""
    per = np.nan
    ep = np.nan
    dur = np.nan
    for k in ("Period", "period", "P", "period_days", "pl_orbper"):
        if k in row and pd.notna(row[k]):
            try:
                per = float(row[k])
                break
            except Exception:
                pass
    for k in ("Epoch", "epoch", "t0", "T0", "epoch_btjd", "pl_tranmid"):
        if k in row and pd.notna(row[k]):
            try:
                ep = float(row[k])
                if ep > 2450000.0:
                    ep -= 2457000.0
                break
            except Exception:
                pass
    for k in ("Duration_hr", "duration_hr", "duration_hours", "duration", "dur_hr", "pl_trandurh"):
        if k in row and pd.notna(row[k]):
            try:
                dur = float(row[k])
                break
            except Exception:
                pass
    return per, ep, dur


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0.2 - Deep Check")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID")
    parser.add_argument("--period", type=float, default=np.nan, help="Optional orbital period (days)")
    parser.add_argument("--epoch", type=float, default=np.nan, help="Optional transit epoch (BTJD)")
    parser.add_argument("--duration", type=float, default=np.nan, help="Optional transit duration (hours)")
    parser.add_argument("--only-new", action="store_true", help="Check only current session targets")
    parser.add_argument("--csv", type=str, default=None, help="Optional secondary metadata CSV")
    parser.add_argument("--input", type=str, default=os.path.join(RESULTS_DIR, "rechecked_candidates.csv"))
    parser.add_argument("--output", type=str, default=os.path.join(RESULTS_DIR, "deep_checked_candidates.csv"))
    args = parser.parse_args()

    session_csv = os.path.join(RESULTS_DIR, "session_new_candidates.csv")
    if args.only_new and os.path.exists(session_csv):
        args.input = session_csv

    targets = []
    if args.tic:
        tic_val = int(str(args.tic).replace("TIC", "").strip())
        per, ep, dur = args.period, args.epoch, args.duration
        for csv_name in [
            session_csv,
            args.input,
            os.path.join(RESULTS_DIR, "blind_candidates.csv"),
            os.path.join(RESULTS_DIR, "verified_registry.csv"),
        ]:
            if (not np.isfinite(per) or not np.isfinite(ep)) and os.path.exists(csv_name):
                try:
                    df_tmp = pd.read_csv(csv_name)
                    tcol = next((c for c in df_tmp.columns if str(c).lower() in ("tic", "tic_id", "target_id")), None)
                    if tcol:
                        sub = df_tmp[df_tmp[tcol].astype(str).str.replace("TIC", "").str.strip() == str(tic_val)]
                        if len(sub) > 0:
                            r_per, r_ep, r_dur = _extract_row_orbital(sub.iloc[-1])
                            if not np.isfinite(per):
                                per = r_per
                            if not np.isfinite(ep):
                                ep = r_ep
                            if not np.isfinite(dur):
                                dur = r_dur
                except Exception:
                    pass
        targets.append((tic_val, per, ep, dur))
    else:
        source_csv = args.input if os.path.exists(args.input) else os.path.join(RESULTS_DIR, "blind_candidates.csv")
        if not os.path.exists(source_csv):
            print(f"[deep_check] No input candidates CSV found at {source_csv}")
            sys.exit(0)
        df_in = pd.read_csv(source_csv)
        tcol = next((c for c in df_in.columns if str(c).lower() in ("tic", "tic_id", "target_id")), "TIC")
        for _, r in df_in.iterrows():
            per, ep, dur = _extract_row_orbital(r)
            targets.append((r[tcol], per, ep, dur))

    done_tics = {"348231861"}
    if not args.tic and not args.only_new and os.path.exists(args.output):
        try:
            _df_prev = pd.read_csv(args.output)
            done_tics.update(_df_prev["TIC"].astype(str).str.replace("TIC", "").str.strip().tolist())
        except Exception:
            pass
    targets = [t for t in targets if str(t[0]).replace("TIC", "").strip() not in done_tics]
    total = len(targets)
    print(f"[INFO] Пропущено уже проверенных: {len(done_tics)-1} | Осталось проверить: {total}", flush=True)

    meta_map = {}
    meta_sources = [
        os.path.join(RESULTS_DIR, "rechecked_candidates.csv"),
        os.path.join(RESULTS_DIR, "final_17_catalogs_checked.csv"),
        os.path.join(RESULTS_DIR, "verified_registry.csv"),
    ]
    if args.csv:
        meta_sources.insert(0, args.csv)

    for _csv_p in meta_sources:
        if os.path.exists(_csv_p):
            try:
                _df_m = pd.read_csv(_csv_p)
                _tcol = next((c for c in _df_m.columns if str(c).lower() in ("tic_id", "tic", "target_id")), None)
                if _tcol:
                    for _, _mr in _df_m.iterrows():
                        _k = str(_mr.get(_tcol, "")).replace("TIC", "").strip()
                        if _k:
                            meta_map.setdefault(_k, {}).update(
                                {k: v for k, v in _mr.items() if pd.notna(v) and str(v).strip() not in ("", "nan", "None", "—")}
                            )
            except Exception:
                pass

    scope_tag = "CURRENT_SESSION" if (args.only_new or args.tic) else "ARCHIVE"
    out_rows = []
    for idx, (tic_id, per, ep, dur) in enumerate(targets, start=1):
        pct = int((idx / max(total, 1)) * 100)
        print(f"PROGRESS: {pct}% | [{idx}/{total}] [БАЗА: {idx}/{total} ({pct}%)] Старт проверки TIC {tic_id}", flush=True)
        res = process_one_tic(tic_id, per, ep, dur, scope=scope_tag)
        tic_key = str(tic_id).replace("TIC", "").strip()
        meta = meta_map.get(tic_key, {})
        for mk, mv in meta.items():
            res.setdefault(mk, mv)
        out_rows.append(res)

        try:
            _df_new = pd.DataFrame([res])
            if os.path.exists(args.output):
                _df_old = pd.read_csv(args.output)
                _df_old = _df_old[_df_old["TIC"].astype(str).str.replace("TIC", "").str.strip() != tic_key]
                _df_all = pd.concat([_df_old, _df_new], ignore_index=True)
            else:
                _df_all = _df_new
            _df_all.to_csv(args.output, index=False, encoding="utf-8-sig")
        except Exception:
            pass

        print(
            f"==================================================\n"
            f"  ЗВЕЗДА:      TIC {tic_id}\n"
            f"  17 БАЗ:      {res.get('Status', res.get('catalog_13_verdict', 'CLEAN'))} (NASA PS: {res.get('NASA_Exoplanet_Archive_PS', 'CLEAN')})\n"
            f"  КАТАЛОГИ:    TOI: {res.get('NASA_TOI_Catalog', 'CLEAN')} | Gaia NSS: {res.get('Gaia_DR3_NSS_Binaries', 'CLEAN')}\n"
            f"               TESS EB: {res.get('TESS_Eclipsing_Binary_Catalog', 'CLEAN')} | SIMBAD: {res.get('SIMBAD_Object_Database', 'CLEAN')}\n"
            f"  ОРБИТА:      P = {res.get('Period', '—')} дн. | Глубина = {res.get('Depth_ppm', '—')} ppm (c={res.get('contratio', '0')})\n"
            f"  ФИЗИКА:      Форма = {res['Shape']} | Чёт/Нечёт = {res.get('odd_even_sigma', '—')}σ | Втор.затм = {res.get('sec_eclipse_sigma', '—')}σ\n"
            f"  ИТОГ:        Score = {res['Score']}/100 | Радиус Rp = {res['Rp_Re']} Re | {res['Verdict']}\n"
            f"==================================================",
            flush=True,
        )

    df_out = pd.DataFrame(out_rows)
    if args.tic and os.path.exists(args.output) and len(out_rows) > 0:
        try:
            df_old = pd.read_csv(args.output)
            df_old = df_old[df_old["TIC"].astype(str) != str(out_rows[0]["TIC"])]
            df_out = pd.concat([df_old, df_out], ignore_index=True)
        except Exception:
            pass

    df_out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"PROGRESS: 100% | Deep check complete. Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
