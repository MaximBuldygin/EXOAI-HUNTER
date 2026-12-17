#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Unified HTML Dashboard Generator (17 Databases + Deblended Rp_true + Dual PNG + ZIP Packs)
Control Word: CLARET-41
"""

import os
import sys
import html, base64
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from exoai_core import normalize_tic, load_registry

BASE_DIR = Path(__file__).resolve().parent
EXE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else BASE_DIR
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "deep_plots"
ZIPS_DIR = RESULTS_DIR / "submission_packs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
ZIPS_DIR.mkdir(parents=True, exist_ok=True)

BASES_17_LIST = [
    "NASA Exoplanet Archive",
    "TESS TOI Catalog",
    "TESS CTOI (ExoFOP)",
    "Kepler KOI / K2 EPIC",
    "TESS Eclipsing Binary (Prsa+22)",
    "ZTF Variable Stars",
    "VSX (AAVSO)",
    "GAIA DR3 NSS / RUWE",
    "ASAS-SN Variable Stars",
    "SIMBAD Database",
    "WDS Double Stars",
    'TESS 21" Crowding',
    "Stellar Density T14/Tmax",
    "★ ESA Gaia DR4",
    "★ ESA CHEOPS",
    "★ PLATO PIC 2.2",
    "★ ESO NGTS",
]


def _is_missing(val) -> bool:
    if val is None or pd.isna(val):
        return True
    s = str(val).strip()
    return (not s) or (s.lower() in ("nan", "none", "nat", "—", "-", "pending", "unknown"))


def _first_valid(row_dict: dict, keys: list, default="—") -> str:
    for k in keys:
        if k in row_dict and not _is_missing(row_dict[k]):
            return str(row_dict[k]).strip()
    return default


def _first_float(row_dict: dict, keys: list, default=-1.0) -> float:
    for k in keys:
        if k in row_dict and not _is_missing(row_dict[k]):
            try:
                return float(row_dict[k])
            except (ValueError, TypeError):
                continue
    return default


def load_merged_targets() -> dict:
    merged = {}
    csv_sources = [
        RESULTS_DIR / "blind_candidates.csv",
        RESULTS_DIR / "rechecked_candidates.csv",
        RESULTS_DIR / "final_13_catalogs_checked.csv",
        RESULTS_DIR / "deep_checked_candidates.csv",
        RESULTS_DIR / "centroid_results.csv",
        RESULTS_DIR / "centroid_checked_candidates.csv",
    ]

    reg = load_registry()
    dfs_to_merge = []
    for fp in csv_sources:
        if fp.is_file():
            try:
                df_part = pd.read_csv(fp, on_bad_lines="skip")
                if not df_part.empty:
                    dfs_to_merge.append(df_part)
            except Exception:
                pass

    if not reg.empty:
        dfs_to_merge.append(reg)

    for df_part in dfs_to_merge:
        tcol = next((c for c in df_part.columns if c.lower() in ("tic_id", "tic", "target_id")), None)
        if not tcol:
            tcol = next((c for c in df_part.columns if "tic" in c.lower()), None)
        if not tcol:
            continue

        for _, r in df_part.iterrows():
            tic = normalize_tic(r.get(tcol, ""))
            if not tic:
                continue
            if tic not in merged:
                merged[tic] = {"tic_id": tic}
            for col, val in r.items():
                if not _is_missing(val):
                    merged[tic][col] = val

    return merged


def find_plots_categorized(tic: str) -> dict:
    search_dirs = [
        ("exe_res", EXE_DIR / "results"), ("exe_plots", EXE_DIR / "deep_plots"), ("results", RESULTS_DIR),
        ("deep_plots", PLOTS_DIR),
        ("results/deep_plots", RESULTS_DIR / "deep_plots"),
        ("plots", BASE_DIR / "plots"),
        (".", BASE_DIR),
    ]
    deep_plot = ""
    tpf_plot = ""
    extra_plots = []
    seen = set()

    for rel_prefix, abs_dir in search_dirs:
        if not abs_dir.is_dir():
            continue
        for fn in sorted(os.listdir(abs_dir)):
            if fn.lower().endswith((".png", ".jpg", ".webp")) and str(tic) in fn:
                if fn in seen:
                    continue
                seen.add(fn)
                rel = "data:image/png;base64," + base64.b64encode((abs_dir / fn).read_bytes()).decode("ascii")
                low = fn.lower()
                if "centroid" in low or "tpf" in low:
                    if not tpf_plot:
                        tpf_plot = rel
                elif "deep" in low:
                    if not deep_plot:
                        deep_plot = rel
                else:
                    extra_plots.append(rel)

    if not deep_plot and extra_plots:
        deep_plot = extra_plots.pop(0)

    all_plots = [p for p in [deep_plot, tpf_plot] + extra_plots if p]
    return {"deep": deep_plot, "tpf": tpf_plot, "all": all_plots}


def ensure_submission_zip(rec: dict) -> str:
    tic = rec["tic"]
    zip_name = f"TIC_{tic}_ExoFOP_Zooniverse_Pack.zip"
    zip_abs = ZIPS_DIR / zip_name
    zip_rel = f"results/submission_packs/{zip_name}"

    summary_txt = (
        f"EXOAI HUNTER v4.0.2 (CLARET-41) — Full Candidate Vetting Package\n"
        f"==================================================================\n"
        f"Target: TIC {tic}\n"
        f"Coordinates: RA={rec['ra']}, Dec={rec['dec']} | Tmag={rec['tmag']} | Teff={rec['teff']} K | R*={rec['r_star']} Rsun\n"
        f"Ephemeris: Period={rec['period']} d | Epoch T0={rec['epoch']} BTJD | Duration={rec['duration_hr']} hr\n"
        f"Photometry: Depth_obs={rec['depth_obs']} ppm | contratio={rec['contratio']} | Depth_true={rec['depth_true']} ppm | SNR/MES={rec['snr']}\n"
        f"Planet Radius: Rp_obs={rec['rp_obs']} R_Earth | Deblended Rp_true={rec['rp_true']} R_Earth\n"
        f"Transit Diagnostics: Shape={rec['shape']} (T23/T14={rec['t23_t14']}) | Odd/Even={rec['odd_even']} sigma | Sec(0.5)={rec['sec_eclipse']} sigma\n"
        f"Deep Vetting Score: {rec['score']}/100 ({rec['final_verdict']})\n"
        f"13-Catalog Cross-Check: {rec['cat13']}\n"
        f"Modern Surveys: Gaia DR4={rec['gaia_dr4']} | CHEOPS={rec['cheops']} | PLATO PIC={rec['plato']} | NGTS={rec['ngts']}\n"
        f"NASA TCE / Archive: {rec['nasa_tce']} | Gaia NEB/RUWE: {rec['neb_risk']}\n"
        f"TPF Centroid Status: {rec['cent_status']} (Offset: {rec['shift_px']} px | Gaia<21\": {rec['gaia_blends']})\n"
        f"ExoFOP-TESS URL: https://exofop.ipac.caltech.edu/tess/target.php?id={tic}\n"
        f"MAST Portal URL: https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=TIC%20{tic}\n"
        f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}\n"
    )

    try:
        with zipfile.ZipFile(zip_abs, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"TIC_{tic}_SUMMARY_EN.txt", summary_txt)
            card_txt = RESULTS_DIR / f"TIC_{tic}_cards_EN.txt"
            if card_txt.is_file():
                zf.write(card_txt, arcname=card_txt.name)
            for p_rel in rec["plots_all"]:
                p_abs = BASE_DIR / p_rel.replace("/", os.sep)
                if p_abs.is_file():
                    zf.write(p_abs, arcname=p_abs.name)
        return zip_rel
    except Exception:
        return ""


def _badge_cls(text: str) -> str:
    up = text.upper()
    if any(k in up for k in ("CLEAN", "ON-TARGET", "GOLD", "IN_PLATO", "IN_NGTS", "OBSERVED", "LOW", "PASS")):
        return "b-green"
    if any(k in up for k in ("HIT", "KNOWN", "CONTAMINATED", "RUWE>1.4", "OFF-TARGET", "REJECT", "HIGH", "FALSE POSITIVE", "GIANT")):
        return "b-red"
    if any(k in up for k in ("WARN", "TIMEOUT", "MODERATE", "MARGINAL", "ALERT", "PENDING", "NOT_IN", "NO_")):
        return "b-warn"
    return "b-gray"


def build_report():
    merged_targets = load_merged_targets()
    if not merged_targets:
        print("[HTML] Реестр кандидатов пуст — сначала запустите поиск и проверку.", flush=True)
        return

    records = []
    for tic, r in merged_targets.items():
        score_num = _first_float(r, ["deep_score", "score", "vetting_score"], 0.0)
        rp_true_num = _first_float(r, ["rp_true_earth", "rp_true", "rp_re", "rp_earth", "rp"], -1.0)
        rp_obs_num = _first_float(r, ["rp_earth", "rp"], -1.0)
        period_num = _first_float(r, ["period", "pl_orbper"], -1.0)
        epoch_num = _first_float(r, ["epoch", "t0", "transit_time"], -1.0)
        dur_num = _first_float(r, ["duration_hr", "duration_hours", "duration"], -1.0)
        depth_obs_num = _first_float(r, ["depth_obs_ppm", "depth_ppm"], -1.0)
        depth_true_num = _first_float(r, ["depth_true_ppm", "depth_ppm"], -1.0)
        snr_num = _first_float(r, ["snr", "mes", "sde"], -1.0)
        tmag_num = _first_float(r, ["tmag", "Tmag"], -1.0)
        teff_num = _first_float(r, ["teff", "Teff"], -1.0)
        rstar_num = _first_float(r, ["r_star", "rstar", "rad", "st_rad"], -1.0)
        contratio_num = _first_float(r, ["tic_contratio", "contratio"], -1.0)
        shift_num = _first_float(r, ["centroid_shift_px", "shift_px", "offset_px"], -1.0)
        gaia_blends_num = _first_float(r, ["gaia_neighbors_21arcsec", "gaia_blends_21"], -1.0)

        cat13 = _first_valid(r, ["catalog_13_verdict", "FINAL_13CAT_VERDICT", "verdict_17"], "PENDING")
        gaia_dr4 = _first_valid(r, ["gaia_dr4_status", "Gaia_DR4"], "—")
        cheops = _first_valid(r, ["cheops_status", "CHEOPS"], "—")
        plato = _first_valid(r, ["plato_pic_status", "PLATO_PIC"], "—")
        ngts = _first_valid(r, ["ngts_status", "NGTS"], "—")
        nasa_tce = _first_valid(r, ["nasa_tce_status", "NASA_Confirmed"], "—")
        neb_risk = _first_valid(r, ["neb_risk", "Gaia_RUWE"], "—")
        cent_status = _first_valid(r, ["centroid_status", "status"], "PENDING")
        final_verdict = _first_valid(r, ["final_verdict", "verdict"], "—")
        scope = _first_valid(r, ["status_scope"], "CURRENT_SESSION")
        shape = _first_valid(r, ["transit_shape", "shape"], "—")
        t23_t14 = _first_valid(r, ["t23_t14"], "—")
        odd_even = _first_valid(r, ["odd_even_sigma"], "—")
        sec_eclipse = _first_valid(r, ["sec_eclipse_sigma"], "—")

        pcat = find_plots_categorized(tic)

        up_all = f"{cat13} {final_verdict} {cent_status} {nasa_tce} {neb_risk}".upper()
        is_rejected = (
            any(k in up_all for k in ("KNOWN", "CONTAMINATED", "OFF-TARGET", "REJECT", "GIANT_STAR", "FALSE POSITIVE"))
            or (rp_true_num > 22.0)
        )
        is_ontarget = "ON-TARGET" in cent_status.upper()
        is_gold = (not is_rejected) and (score_num >= 75.0) and is_ontarget
        has_tpf = bool(pcat["tpf"])

        if is_gold:
            rank = 0
        elif not is_rejected and (score_num >= 65.0 or is_ontarget):
            rank = 1
        elif not is_rejected:
            rank = 2
        else:
            rank = 3

        rec = {
            "tic": tic,
            "scope": scope,
            "ra": _first_valid(r, ["ra", "RA"], "—"),
            "dec": _first_valid(r, ["dec", "Dec"], "—"),
            "tmag": f"{tmag_num:.2f}" if tmag_num >= 0 else "—",
            "teff": f"{teff_num:.0f}" if teff_num > 0 else "—",
            "r_star": f"{rstar_num:.2f}" if rstar_num > 0 else "—",
            "period": f"{period_num:.5f}" if period_num > 0 else "—",
            "epoch": f"{epoch_num:.4f}" if epoch_num > 0 else "—",
            "duration_hr": f"{dur_num:.2f}" if dur_num > 0 else "—",
            "depth_obs": f"{depth_obs_num:.0f}" if depth_obs_num > 0 else "—",
            "depth_true": f"{depth_true_num:.0f}" if depth_true_num > 0 else "—",
            "snr": f"{snr_num:.1f}" if snr_num > 0 else "—",
            "contratio": f"{contratio_num:.3f}" if contratio_num >= 0 else "0.000",
            "rp_obs": f"{rp_obs_num:.2f}" if rp_obs_num > 0 else "—",
            "rp_true": f"{rp_true_num:.2f}" if rp_true_num > 0 else "—",
            "rp_true_num": rp_true_num,
            "score": f"{score_num:.1f}" if score_num > 0 else "—",
            "score_num": score_num,
            "shape": shape,
            "t23_t14": t23_t14,
            "odd_even": odd_even,
            "sec_eclipse": sec_eclipse,
            "cat13": cat13,
            "gaia_dr4": gaia_dr4,
            "cheops": cheops,
            "plato": plato,
            "ngts": ngts,
            "nasa_tce": nasa_tce,
            "neb_risk": neb_risk,
            "cent_status": cent_status,
            "shift_px": f"{shift_num:.3f}" if shift_num >= 0 else "—",
            "gaia_blends": f"{int(gaia_blends_num)}" if gaia_blends_num >= 0 else "—",
            "final_verdict": final_verdict,
            "plot_deep": pcat["deep"],
            "plot_tpf": pcat["tpf"],
            "plots_all": pcat["all"],
            "has_tpf": has_tpf,
            "is_gold": is_gold,
            "is_rejected": is_rejected,
            "rank": rank,
        }

        rec["zip_rel"] = ensure_submission_zip(rec)
        records.append(rec)

    records.sort(key=lambda x: (x["rank"], -x["score_num"], x["tic"]))

    rows_html = []
    gold_count = 0
    rejected_count = 0
    deep_plots_count = 0
    tpf_plots_count = 0

    for rec in records:
        tic = html.escape(rec["tic"])
        if rec["is_gold"]:
            gold_count += 1
            row_cls = "gold-row"
        elif rec["is_rejected"]:
            rejected_count += 1
            row_cls = "blend-row"
        elif rec["score_num"] >= 65.0:
            row_cls = "clean-row"
        else:
            row_cls = ""

        if rec["plot_deep"]:
            deep_plots_count += 1
        if rec["plot_tpf"]:
            tpf_plots_count += 1

        detail_caption = (
            f"TIC {rec['tic']} | Tmag={rec['tmag']} | Teff={rec['teff']}K | R*={rec['r_star']} Rsun | "
            f"P={rec['period']} d | T0={rec['epoch']} | Depth_true={rec['depth_true']} ppm | "
            f"Rp_true={rec['rp_true']} Re | Score={rec['score']}/100 | Centroid={rec['cent_status']} ({rec['shift_px']} px, Gaia<21\": {rec['gaia_blends']})"
        )
        esc_cap = html.escape(detail_caption)

        if rec["plot_deep"]:
            sp_d = html.escape(rec["plot_deep"])
            slot_deep = (
                f'<div class="thumb-box">'
                f'<img src="{sp_d}" class="thumb" alt="Deep Check TIC {tic}" onclick="openModal(\'{sp_d}\', \'{esc_cap}\')">'
                f'<span class="thumb-lbl">1. Кривая и фаза</span>'
                f'</div>'
            )
        else:
            slot_deep = '<div class="thumb-empty">Нет графика<br>Deep Check</div>'

        if rec["plot_tpf"]:
            sp_t = html.escape(rec["plot_tpf"])
            slot_tpf = (
                f'<div class="thumb-box">'
                f'<img src="{sp_t}" class="thumb tpf-border" alt="TPF 4-Panel TIC {tic}" onclick="openModal(\'{sp_t}\', \'{esc_cap}\')">'
                f'<span class="thumb-lbl tpf-lbl">2. TPF 4-Panel + Gaia</span>'
                f'</div>'
            )
        else:
            slot_tpf = '<div class="thumb-empty">Нет TPF-снимка<br><small>Нажми кнопку 3 в GUI</small></div>'

        card_cell = f'<div class="thumb-row">{slot_deep}{slot_tpf}</div><div class="hint">Кликни по любой карточке для увеличения</div>'

        star_meta = f"Tmag={html.escape(rec['tmag'])}"
        if rec["teff"] != "—" or rec["r_star"] != "—":
            star_meta += f"<br>Teff={html.escape(rec['teff'])}K | R*={html.escape(rec['r_star'])}R☉"

        ephem_html = (
            f"<b>{html.escape(rec['period'])} d</b>"
            f"<div class='mini muted'>T₀: {html.escape(rec['epoch'])}</div>"
            f"<div class='mini muted'>Длит: {html.escape(rec['duration_hr'])} ч | SNR: {html.escape(rec['snr'])}</div>"
        )

        rp_html = f"<b>{html.escape(rec['rp_true'])} R⊕</b>"
        if rec["rp_obs"] != "—":
            rp_html += f"<div class='mini muted'>obs: {html.escape(rec['rp_obs'])} (c={html.escape(rec['contratio'])})</div>"
        if rec["depth_true"] != "—":
            rp_html += f"<div class='mini muted'>Глуб: {html.escape(rec['depth_true'])} ppm</div>"

        shape_html = ""
        if rec["shape"] != "—":
            shape_html = (
                f"<div class='mini'>{html.escape(rec['shape'])}</div>"
                f"<div class='mini muted'>O/E: {html.escape(rec['odd_even'])}σ | Sec: {html.escape(rec['sec_eclipse'])}σ</div>"
            )

        modern_html = (
            f"<div class='m-grid'>"
            f"<span class='badge {_badge_cls(rec['gaia_dr4'])}'>DR4: {html.escape(rec['gaia_dr4'])}</span> "
            f"<span class='badge {_badge_cls(rec['cheops'])}'>CHEOPS: {html.escape(rec['cheops'])}</span><br>"
            f"<span class='badge {_badge_cls(rec['plato'])}'>PLATO: {html.escape(rec['plato'])}</span> "
            f"<span class='badge {_badge_cls(rec['ngts'])}'>NGTS: {html.escape(rec['ngts'])}</span>"
            f"</div>"
        )

        cat_html = (
            f"<span class='badge {_badge_cls(rec['cat13'])}'>{html.escape(rec['cat13'])}</span><br>"
            f"<small class='muted'>NASA: {html.escape(rec['nasa_tce'])}</small><br>"
            f"<small class='muted'>Gaia NEB: {html.escape(rec['neb_risk'])}</small>"
        )

        cent_html = (
            f"<span class='badge {_badge_cls(rec['cent_status'])}'>{html.escape(rec['cent_status'])}</span>"
            f"<div class='mini muted'>сдвиг: {html.escape(rec['shift_px'])} px | Gaia&lt;21&quot;: {html.escape(rec['gaia_blends'])}</div>"
        )

        exofop_url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
        mast_url = f"https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=TIC%20{tic}"
        zip_btn = f'<br><a class="zip-btn" href="{html.escape(rec["zip_rel"])}" download>⬇ ZIP-пакет</a>' if rec["zip_rel"] else ""

        rows_html.append(f"""
        <tr class="{row_cls}"
            data-tic="{tic}"
            data-gold="{1 if rec['is_gold'] else 0}"
            data-hastpf="{1 if rec['has_tpf'] else 0}"
            data-hasplot="{1 if rec['plots_all'] else 0}"
            data-session="{1 if rec['scope'] == 'CURRENT_SESSION' else 0}">
            <td>
                <b>TIC {tic}</b><br>
                <small class="muted">{star_meta}</small><br>
                <span class="scope-tag">{html.escape(rec['scope'])}</span>
            </td>
            <td>{card_cell}</td>
            <td>{ephem_html}</td>
            <td>{rp_html}</td>
            <td><b>{html.escape(rec['score'])}/100</b>{shape_html}</td>
            <td>{cat_html}</td>
            <td>{modern_html}</td>
            <td>{cent_html}</td>
            <td>
                <a href="{exofop_url}" target="_blank">ExoFOP-TESS</a><br>
                <a href="{mast_url}" target="_blank">MAST</a>{zip_btn}
            </td>
        </tr>
        """)

    pills_html = "".join(
        f"<span class='pill {'pill-new' if b.startswith('★') else ''}'>{html.escape(b)}</span>"
        for b in BASES_17_LIST
    )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    page = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>EXOAI HUNTER v4.0.2 — Сводный отчёт (17 архивов + CLARET-41 + 4-Panel TPF)</title>
<style>
    body {{ font-family: 'Segoe UI', sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 20px; }}
    .wrap {{ max-width: 1760px; margin: 0 auto; }}
    h1 {{ color: #38bdf8; margin: 0 0 4px 0; }}
    .meta {{ color: #94a3b8; margin-bottom: 16px; font-size: 13.5px; }}
    .cards {{ display: flex; gap: 14px; margin-bottom: 16px; }}
    .card {{ background: #1e293b; padding: 12px 18px; border-radius: 10px; flex: 1; border: 1px solid #334155; }}
    .card b {{ font-size: 24px; color: #38bdf8; display: block; margin-top: 2px; }}
    .pills {{ margin-bottom: 16px; display: flex; flex-wrap: wrap; gap: 6px; }}
    .pill {{ background: #1e293b; border: 1px solid #334155; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; color: #cbd5e1; }}
    .pill-new {{ border-color: #f59e0b; color: #fcd34d; background: rgba(245, 158, 11, 0.12); font-weight: bold; }}
    .toolbar {{ margin-bottom: 14px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    button {{ background: #0284c7; color: white; border: none; padding: 8px 13px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 13px; }}
    button.sec {{ background: #0d9488; }}
    button.purp {{ background: #7c3aed; }}
    button.warn {{ background: #b45309; }}
    input.search {{ background: #1e293b; border: 1px solid #475569; color: #f8fafc; padding: 7px 12px; border-radius: 6px; font-size: 13px; width: 210px; }}
    table {{ width: 100%; border-collapse: collapse; background: #0f172a; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid #1e293b; text-align: left; font-size: 13px; vertical-align: middle; }}
    th {{ background: #1e293b; color: #7dd3fc; font-size: 12.5px; }}
    .gold-row {{ background: rgba(16, 185, 129, 0.18); }}
    .blend-row {{ background: rgba(239, 68, 68, 0.13); }}
    .clean-row {{ background: rgba(56, 189, 248, 0.08); }}
    .thumb-row {{ display: flex; gap: 6px; flex-wrap: nowrap; align-items: center; }}
    .thumb-box {{ position: relative; display: inline-block; }}
    .thumb {{ width: 195px; height: 120px; object-fit: cover; border-radius: 6px; border: 1px solid #38bdf8; cursor: zoom-in; display: block; }}
    .tpf-border {{ border-color: #a855f7; }}
    .thumb-lbl {{ position: absolute; bottom: 4px; left: 4px; background: rgba(15, 23, 42, 0.88); color: #7dd3fc; font-size: 10px; font-weight: bold; padding: 1px 6px; border-radius: 4px; }}
    .tpf-lbl {{ color: #e9d5ff; }}
    .thumb-empty {{ width: 195px; height: 120px; border-radius: 6px; border: 1px dashed #334155; background: rgba(30, 41, 59, 0.45); color: #64748b; font-size: 11px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; box-sizing: border-box; padding: 6px; }}
    .hint {{ font-size: 10.5px; color: #94a3b8; margin-top: 3px; }}
    .badge {{ padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: bold; display: inline-block; margin-bottom: 2px; }}
    .b-green {{ background: #065f46; color: #a7f3d0; }}
    .b-red {{ background: #991b1b; color: #fecaca; }}
    .b-warn {{ background: #78350f; color: #fde68a; }}
    .b-gray {{ background: #334155; color: #cbd5e1; }}
    .muted {{ color: #94a3b8; }}
    .mini {{ font-size: 11.5px; margin-top: 2px; }}
    .scope-tag {{ font-size: 10px; color: #64748b; }}
    a {{ color: #38bdf8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .zip-btn {{ display: inline-block; margin-top: 4px; background: #059669; color: #ffffff !important; padding: 3px 8px; border-radius: 5px; font-size: 11.5px; font-weight: bold; text-decoration: none !important; }}
    .zip-btn:hover {{ background: #10b981; }}
    .modal {{ display: none; position: fixed; z-index: 999; left: 0; top: 0; width: 100%; height: 100%; background: rgba(2,6,23,0.92); align-items: center; justify-content: center; flex-direction: column; padding: 20px; box-sizing: border-box; }}
    .modal img {{ max-width: 95vw; max-height: 85vh; width: auto; height: auto; object-fit: contain; border: 2px solid #38bdf8; border-radius: 8px; }}
    .modal-cap {{ color: #e2e8f0; margin-top: 12px; font-size: 14.5px; font-weight: bold; background: #1e293b; padding: 8px 16px; border-radius: 8px; border: 1px solid #334155; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
    <h1>EXOAI HUNTER v4.0.2 — Сводный реестр кандидатов (17 баз + CLARET-41)</h1>
    <div class="meta">Сгенерировано: {now_str} | Источники: verified_registry.csv + deep_checked_candidates.csv + rechecked_candidates.csv | TransitNet v4 + 17 архивов</div>

    <div class="cards">
        <div class="card"><span>Уникальных целей в реестре</span><b>{len(records)}</b></div>
        <div class="card"><span>Графиков Deep Check / Пикселей TPF</span><b>{deep_plots_count} / {tpf_plots_count}</b></div>
        <div class="card"><span>Золотые кандидаты (ON-TARGET, Score ≥ 75)</span><b>{gold_count}</b></div>
        <div class="card"><span>Отсеяно (дубли / EB / OFF-TARGET / гиганты)</span><b>{rejected_count}</b></div>
    </div>

    <div class="pills">{pills_html}</div>

    <div class="toolbar">
        <input type="text" id="ticSearch" class="search" placeholder="Поиск по TIC ID..." oninput="applyFilters()">
        <button onclick="toggleFilter('gold')">Только золотые (ON-TARGET)</button>
        <button class="purp" onclick="toggleFilter('tpf')">Только с пикселями TPF</button>
        <button class="sec" onclick="toggleFilter('plots')">Только с карточками PNG</button>
        <button class="warn" onclick="toggleFilter('session')">Только текущий сеанс</button>
        <a href="https://www.zooniverse.org/groups/3835675" target="_blank" style="margin-left:auto;background:#334155;color:#fff;padding:8px 14px;border-radius:6px;font-weight:bold;text-decoration:none;">Группа EXOAI HUNTER (Zooniverse)</a>
    </div>

    <table id="candTable">
        <thead>
            <tr>
                <th>Цель и звезда (TIC)</th>
                <th>1. Кривая Deep Check &nbsp;|&nbsp; 2. TPF 4-Panel + Gaia</th>
                <th>Эфемериды и SNR</th>
                <th>Rp_true и глубина</th>
                <th>Deep Score и форма</th>
                <th>13 Каталогов + NASA/NEB</th>
                <th>4 Новых обзора (DR4/CHEOPS/PLATO/NGTS)</th>
                <th>TPF Центроид</th>
                <th>Архивы и ZIP</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows_html)}
        </tbody>
    </table>
</div>

<div id="imgModal" class="modal" onclick="this.style.display='none'">
    <img id="modalImg" src="">
    <div id="modalCap" class="modal-cap"></div>
</div>

<script>
const state = {{ gold: false, tpf: false, plots: false, session: false }};
function toggleFilter(key) {{
    state[key] = !state[key];
    applyFilters();
}}
function applyFilters() {{
    const q = document.getElementById('ticSearch').value.trim();
    document.querySelectorAll('#candTable tbody tr').forEach(tr => {{
        const okTic = !q || tr.getAttribute('data-tic').includes(q);
        const okGold = !state.gold || tr.getAttribute('data-gold') === '1';
        const okTpf = !state.tpf || tr.getAttribute('data-hastpf') === '1';
        const okPlot = !state.plots || tr.getAttribute('data-hasplot') === '1';
        const okSess = !state.session || tr.getAttribute('data-session') === '1';
        tr.style.display = (okTic && okGold && okTpf && okPlot && okSess) ? '' : 'none';
    }});
}}
function openModal(src, title) {{
    document.getElementById('modalImg').src = src;
    document.getElementById('modalCap').innerText = title + ' — (нажми в любом месте, чтобы закрыть)';
    document.getElementById('imgModal').style.display = 'flex';
}}
</script>
</body>
</html>
"""
    out_root = BASE_DIR / "EXOAI_HUNTER_v4_Report.html"
    out_res = RESULTS_DIR / "EXOAI_HUNTER_v4_Report.html"
    out_root.write_text(page, encoding="utf-8")
    out_res.write_text(page, encoding="utf-8")
    if EXE_DIR != BASE_DIR:
        (EXE_DIR / "EXOAI_HUNTER_v4_Report.html").write_text(page, encoding="utf-8")
    print(f"[HTML] Отчёт v4.0.2 создан: {out_root} (Всего: {len(records)}, Deep PNG: {deep_plots_count}, TPF PNG: {tpf_plots_count}, Золотых: {gold_count})", flush=True)


if __name__ == "__main__":
    build_report()
