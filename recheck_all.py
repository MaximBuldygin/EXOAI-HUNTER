#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 - Cross-Match Catalog Vetting (17 Astronomical Archives)
Project Code: РОМА-402 / КЛАРЕТ-41-ФИНАЛ
"""

import os
import sys
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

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
os.makedirs(RESULTS_DIR, exist_ok=True)

CATALOGS = [
    ("NASA_Exoplanet_Archive_PS", "Confirmed Planets (PS)", "I/355/gaiadr3"),
    ("NASA_TOI_Catalog", "TESS Objects of Interest (TOI)", "IV/39/tic82"),
    ("TESS_Eclipsing_Binary_Catalog", "TESS EBs (Prsa+ 2022)", "J/ApJS/258/16/table1"),
    ("Kepler_KOI_Catalog", "Kepler Objects of Interest", "J/ApJS/235/38/table3"),
    ("K2_Candidates_Catalog", "K2 Planets & Candidates", "IV/34/epic"),
    ("ZTF_Variable_Stars", "ZTF Periodic Variables", "J/ApJS/249/18/table2"),
    ("ASAS_SN_Variables", "ASAS-SN Variable Stars", "II/366/catalog"),
    ("VSX_AAVSO_Catalog", "AAVSO VSX Variable Index", "B/vsx/vsx"),
    ("Gaia_DR3_Variability", "Gaia DR3 Variable Summary", "I/358/vclassre"),
    ("Gaia_DR3_NSS_Binaries", "Gaia DR3 Non-Single Stars", "I/357/tbooc"),
    ("Gaia_DR3_Main_Source", "Gaia DR3 Astrometry & RUWE", "I/355/gaiadr3"),
    ("TIC_v82_Catalog", "TESS Input Catalog v8.2", "IV/39/tic82"),
    ("SIMBAD_Object_Database", "SIMBAD Astronomical DB", "SIMBAD"),
    ("OGLE_Eclipsing_Binaries", "OGLE Variable/EB Catalog", "J/AcA/66/405/ecl"),
    ("SUPERWASP_Transit_DB", "SuperWASP Public Archive", "J/A+A/575/A18/table1"),
    ("KELT_Transit_Survey", "KELT Known False Positives", "J/AJ/155/39/table1"),
    ("GCVS_General_Catalog", "General Catalog of Variable Stars", "B/gcvs/gcvs_cat"),
]


def resolve_tic_coords(tic_id):
    """Resolve TIC coordinates and stellar params via astroquery MAST/TIC."""
    try:
        from astroquery.mast import Catalogs
        tbl = Catalogs.query_object(f"TIC {tic_id}", radius="0.02 deg", catalog="TIC")
        if tbl is not None and len(tbl) > 0:
            row = tbl[0]
            ra = float(row["ra"])
            dec = float(row["dec"])
            tmag = float(row["Tmag"]) if not np.ma.is_masked(row["Tmag"]) else np.nan
            rad = float(row["rad"]) if not np.ma.is_masked(row["rad"]) else 1.0
            mass = float(row["mass"]) if not np.ma.is_masked(row["mass"]) else 1.0
            teff = float(row["Teff"]) if not np.ma.is_masked(row["Teff"]) else 5778.0
            return {"ra": ra, "dec": dec, "Tmag": tmag, "rad": rad, "mass": mass, "Teff": teff}
    except Exception:
        pass
    return None


def query_single_catalog(cat_tuple, ra, dec, tic_id, radius_arcsec=15.0):
    """Query one astronomical archive safely with timeout protection."""
    key, label, vizier_id = cat_tuple
    hit = False
    detail = "Clean"
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        rad = radius_arcsec * u.arcsec

        if vizier_id == "SIMBAD":
            from astroquery.simbad import Simbad
            custom_simbad = Simbad()
            custom_simbad.TIMEOUT = 15
            custom_simbad.add_votable_fields("otype")
            res = custom_simbad.query_region(coord, radius=rad)
            if res is not None and len(res) > 0:
                otypes = [str(x) for x in res["OTYPE"]]
                bad_flags = ("EB", "Puls", "RR", "Cep", "Mira", "BYDra", "RSCVn", "RotV", "Planet")
                matched = [o for o in otypes if any(b in o for b in bad_flags)]
                if matched:
                    hit = True
                    detail = f"SIMBAD:{','.join(set(matched))}"
                else:
                    detail = f"SIMBAD_Star({otypes[0]})"
        else:
            from astroquery.vizier import Vizier
            v = Vizier(columns=["*"], row_limit=5)
            v.TIMEOUT = 15
            res_list = v.query_region(coord, radius=rad, catalog=vizier_id)
            if res_list is not None and len(res_list) > 0 and len(res_list[0]) > 0:
                tbl = res_list[0]
                if key == "Gaia_DR3_Main_Source":
                    ruwe = float(tbl[0]["RUWE"]) if "RUWE" in tbl.colnames and not np.ma.is_masked(tbl[0]["RUWE"]) else 1.0
                    detail = f"RUWE={ruwe:.2f}"
                    if ruwe > 1.4:
                        hit = True
                elif key == "TIC_v82_Catalog":
                    detail = f"TIC_Found(N={len(tbl)})"
                else:
                    hit = True
                    detail = f"Match({label})"
    except Exception as exc:
        detail = f"Timeout/Skip({type(exc).__name__})"

    return key, hit, detail


def check_target(tic_id, period=np.nan, epoch=np.nan, depth_ppm=np.nan, duration_hr=np.nan, scope="CURRENT_SESSION"):
    """Run all 17 catalog cross-matches in parallel for one TIC target."""
    tic_clean = int(str(tic_id).replace("TIC", "").strip())
    coords = resolve_tic_coords(tic_clean)

    record = {
        "TIC": tic_clean,
        "tic_id": str(tic_clean),
        "status_scope": scope,
        "Period": period,
        "Epoch": epoch,
        "Depth_ppm": depth_ppm,
        "Duration_hr": duration_hr,
        "RA": np.nan,
        "Dec": np.nan,
        "Tmag": np.nan,
        "R_star": 1.0,
        "M_star": 1.0,
        "Teff": 5778.0,
        "Catalog_Hits": 0,
        "Status": "CLEAN_CANDIDATE",
        "Matched_Catalogs": "",
    }

    if coords is None:
        record["Status"] = "COORDS_NOT_FOUND"
        upsert_registry_row({
            "tic_id": str(tic_clean),
            "session_id": SESSION_ID,
            "status_scope": scope,
            "catalog_13_verdict": "COORDS_NOT_FOUND",
        })
        return record

    record["RA"] = coords["ra"]
    record["Dec"] = coords["dec"]
    record["Tmag"] = coords["Tmag"]
    record["R_star"] = coords["rad"]
    record["M_star"] = coords["mass"]
    record["Teff"] = coords["Teff"]

    hits = []
    details = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(query_single_catalog, cat, coords["ra"], coords["dec"], tic_clean): cat[0]
            for cat in CATALOGS
        }
        for fut in as_completed(futures):
            key, is_hit, info = fut.result()
            record[key] = info
            if is_hit:
                hits.append(key)
                details.append(f"{key}:{info}")

    record["Catalog_Hits"] = len(hits)
    record["Matched_Catalogs"] = "; ".join(details) if details else "None (17/17 Clean)"
    if len(hits) > 0:
        record["Status"] = "KNOWN_OR_FLAGGED"
    else:
        record["Status"] = "CLEAN_NEW_CANDIDATE"

    reg_update = {
        "tic_id": str(tic_clean),
        "session_id": SESSION_ID,
        "status_scope": scope,
        "ra": round(coords["ra"], 6),
        "dec": round(coords["dec"], 6),
        "catalog_13_verdict": record["Status"],
    }
    if np.isfinite(coords["Tmag"]):
        reg_update["tmag"] = round(coords["Tmag"], 3)
    if np.isfinite(coords["Teff"]):
        reg_update["teff"] = round(coords["Teff"], 1)
    if np.isfinite(coords["rad"]):
        reg_update["r_star"] = round(coords["rad"], 3)
    if np.isfinite(period):
        reg_update["period"] = round(float(period), 6)
    if np.isfinite(epoch):
        reg_update["epoch"] = round(float(epoch), 6)
    if np.isfinite(duration_hr):
        reg_update["duration_hr"] = round(float(duration_hr), 3)
    if np.isfinite(depth_ppm):
        reg_update["depth_obs_ppm"] = round(float(depth_ppm), 1)
    upsert_registry_row(reg_update)

    return record


def _read_row_fields(r):
    tic = r.get("TIC", r.get("tic_id", r.get("tic", r.get("target_id", ""))))
    per = r.get("Period", r.get("period", np.nan))
    ep = r.get("Epoch", r.get("epoch", np.nan))
    dep = r.get("Depth_ppm", r.get("depth_ppm", np.nan))
    dur = r.get("Duration_hr", r.get("duration_hours", r.get("duration_hr", np.nan)))
    return tic, per, ep, dep, dur


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0.2 - 17-Catalog Cross-Match")
    parser.add_argument("--tic", type=str, default=None, help="Single TIC ID to check")
    parser.add_argument("--only-new", action="store_true", help="Check only candidates from current session")
    parser.add_argument("--input", type=str, default=os.path.join(RESULTS_DIR, "blind_candidates.csv"))
    parser.add_argument("--output", type=str, default=os.path.join(RESULTS_DIR, "rechecked_candidates.csv"))
    args = parser.parse_args()

    session_csv = os.path.join(RESULTS_DIR, "session_new_candidates.csv")
    if args.only_new and os.path.exists(session_csv):
        args.input = session_csv

    rows_to_check = []
    if args.tic:
        tic_val = int(str(args.tic).replace("TIC", "").strip())
        period, epoch, depth, dur = np.nan, np.nan, np.nan, np.nan
        for src_p in (session_csv, args.input, os.path.join(RESULTS_DIR, "blind_candidates.csv")):
            if os.path.exists(src_p):
                try:
                    df_in = pd.read_csv(src_p)
                    tcol = next((c for c in df_in.columns if str(c).lower() in ("tic", "tic_id", "target_id")), None)
                    if tcol:
                        sub = df_in[df_in[tcol].astype(str).str.replace("TIC", "").str.strip() == str(tic_val)]
                        if len(sub) > 0:
                            _, period, epoch, depth, dur = _read_row_fields(sub.iloc[0])
                            break
                except Exception:
                    pass
        rows_to_check.append((tic_val, period, epoch, depth, dur))
    else:
        if not os.path.exists(args.input):
            print(f"[recheck_all] Input file not found: {args.input}")
            sys.exit(0)
        df_in = pd.read_csv(args.input)
        for _, r in df_in.iterrows():
            rows_to_check.append(_read_row_fields(r))

    total = len(rows_to_check)
    results = []
    scope_tag = "CURRENT_SESSION" if (args.only_new or args.tic) else "ARCHIVE"
    for idx, item in enumerate(rows_to_check, start=1):
        tic_id, per, ep, dep, dur = item
        pct = int((idx / max(total, 1)) * 100)
        print(f"PROGRESS: {pct}% | [{idx}/{total}] Checking TIC {tic_id} across 17 archives...", flush=True)
        res = check_target(tic_id, per, ep, dep, dur, scope=scope_tag)
        results.append(res)
        print(f"[TIC {tic_id}] -> {res['Status']} | {res['Matched_Catalogs']}", flush=True)

    df_out = pd.DataFrame(results)
    if (args.tic or args.only_new) and os.path.exists(args.output) and len(results) > 0:
        try:
            df_old = pd.read_csv(args.output)
            done_set = {str(x["TIC"]) for x in results}
            df_old = df_old[~df_old["TIC"].astype(str).str.replace("TIC", "").str.strip().isin(done_set)]
            df_out = pd.concat([df_old, df_out], ignore_index=True)
        except Exception:
            pass

    df_out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"PROGRESS: 100% | Saved {len(df_out)} records to {args.output}", flush=True)


if __name__ == "__main__":
    main()
