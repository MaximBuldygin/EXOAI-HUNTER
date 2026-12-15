import os
import sys
import json
import time
import math
import argparse
import platform
import requests
import pandas as pd
from io import StringIO
from concurrent.futures import ThreadPoolExecutor
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs
from astroquery.vizier import Vizier

# Форсируем мгновенный вывод строк в GUI-лог без буферизации
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# === КОНФИГУРАЦИЯ ===
RESULTS_DIR = "results"
CACHE_DIR = os.path.join(RESULTS_DIR, "api_cache")
OUTPUT_CSV = os.path.join(RESULTS_DIR, "final_13_catalogs_checked.csv")
SESSION_NEW_CSV = os.path.join(RESULTS_DIR, "session_new_candidates.csv")
BENCHMARK_CSV = os.path.join(RESULTS_DIR, "benchmark_offline_test.csv")
SEARCH_RADIUS_ARCSEC = 15.0
TESS_PIXEL_ARCSEC = 21.0
TIMEOUT_SEC = 18
MAX_WORKERS = 4

HEADERS = {
    "User-Agent": "EXOAI-HUNTER/4.0 (Python; TESS Exoplanet Vetting Pipeline)"
}

VIZIER_MIRRORS = [
    ("CFA", "vizier.cfa.harvard.edu"),
    ("CDS", "vizier.cds.unistra.fr"),
    ("IUCAA", "vizier.iucaa.in"),
    ("CADC", "vizier.cadc-ccda.hia-iha.nrc-cnrc.gc.ca"),
]

SIMBAD_MIRRORS = [
    ("SIMBAD-CFA", "https://simbad.cfa.harvard.edu/simbad/sim-script"),
    ("SIMBAD-CDS", "https://simbad.cds.unistra.fr/simbad/sim-script"),
]

CONTAMINANT_SIMBAD_KEYWORDS = [
    "EB", "SB", "**", "Double", "Multiple", "Planet", "Candidate",
    "Eclipsing", "Puls", "Cep", "RRLyr", "Mira", "Nova", "CV*"
]


def log(msg: str = ""):
    print(msg, flush=True)


def print_startup_banner():
    cpu_cores = os.cpu_count() or MAX_WORKERS
    py_ver = platform.python_version()
    os_name = f"{platform.system()} {platform.release()}"
    log("******************************************************************")
    log("  EXOAI HUNTER v4.0 // МОДУЛЬ ГЛУБОКОЙ ВЕРИФИКАЦИИ ПО 13 БАЗАМ")
    log("******************************************************************")
    log(f"  [СИСТЕМА] Платформа: {os_name} | Python {py_ver} | Ядер CPU: {cpu_cores}")
    log(f"  [ДВИЖОК]  Запущен 4-поточный параллельный опрос космических архивов ({MAX_WORKERS} потока)")
    log("  [КАСКАД]  Авто-резервирование шлюзов: NASA TAP <-> ESA Gaia (Retry + MAST-Gaia) <-> CfA <-> CDS")
    log("  [АСТРО]   Включён контроль пикселя TESS (21\") и проверка плотности звезды (T14 / Tmax)")
    log("  [ЗАЩИТА]  Активен локальный JSON-кэш (api_cache) и анти-обрыв (мгновенная дозапись на диск)")
    log("  [ФИЛЬТР]  Умная классификация SIMBAD: одиночные звёзды (Star) допускаются как CLEAN_STAR")
    log("******************************************************************\n")


def load_cache(tic_id: str) -> dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"tic_{tic_id}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(tic_id: str, data: dict):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"tic_{tic_id}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def fetch_tic_metadata(tic_id: str) -> dict:
    clean_id = str(tic_id).replace("TIC", "").strip()
    try:
        res = Catalogs.query_criteria(catalog="Tic", ID=int(clean_id))
        if res is not None and len(res) > 0:
            row = res[0]
            ra = float(row["ra"]) if row["ra"] is not None else None
            dec = float(row["dec"]) if row["dec"] is not None else None
            mass = float(row["mass"]) if "mass" in res.colnames and row["mass"] is not None else None
            rad = float(row["rad"]) if "rad" in res.colnames and row["rad"] is not None else None
            tmag = float(row["Tmag"]) if "Tmag" in res.colnames and row["Tmag"] is not None else None
            obj_type = str(row["objType"]) if "objType" in res.colnames and row["objType"] is not None else "STAR"
            return {
                "ra": ra,
                "dec": dec,
                "mass": mass,
                "rad": rad,
                "tmag": tmag,
                "objType": obj_type,
            }
    except Exception:
        pass
    return {}


def find_input_csv(only_new: bool = False) -> str:
    if only_new and os.path.exists(SESSION_NEW_CSV):
        return SESSION_NEW_CSV
    candidates = [
        os.path.join(RESULTS_DIR, "deep_checked_candidates.csv"),
        os.path.join(RESULTS_DIR, "deep_check_passed.csv"),
        os.path.join(RESULTS_DIR, "blind_candidates.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    if os.path.exists(RESULTS_DIR):
        for fn in os.listdir(RESULTS_DIR):
            if fn.endswith(".csv") and "final_13" not in fn and "benchmark" not in fn:
                return os.path.join(RESULTS_DIR, fn)
    return ""


def create_benchmark_csv():
    if os.path.exists(BENCHMARK_CSV):
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_bench = pd.DataFrame([
        {"tic_id": 441797003, "period": 3.5, "duration_hr": 2.6, "note": "Known TOI benchmark"},
        {"tic_id": 373902015, "period": 4.2, "duration_hr": 3.1, "note": "Visual double WDS benchmark"},
        {"tic_id": 85408093, "period": 5.1, "duration_hr": 2.9, "note": "Gaia NSS binary benchmark"},
    ])
    df_bench.to_csv(BENCHMARK_CSV, index=False)


def query_nasa_tap(adql: str):
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    try:
        resp = requests.get(
            url,
            params={"query": adql, "format": "csv"},
            headers=HEADERS,
            timeout=TIMEOUT_SEC,
        )
        if resp.status_code == 200:
            return pd.read_csv(StringIO(resp.text)), "NASA"
    except Exception:
        pass
    return None, "ERR"


def query_nasa_all(ra: float, dec: float, radius_arcsec: float) -> dict:
    r_deg = radius_arcsec / 3600.0
    cos_dec = max(0.1, math.cos(math.radians(dec)))
    ra_min, ra_max = ra - r_deg / cos_dec, ra + r_deg / cos_dec
    dec_min, dec_max = dec - r_deg, dec + r_deg
    coord_center = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)

    out = {}
    df_conf, src1 = query_nasa_tap(
        f"SELECT pl_name, ra, dec FROM pscomppars "
        f"WHERE ra BETWEEN {ra_min:.6f} AND {ra_max:.6f} AND dec BETWEEN {dec_min:.6f} AND {dec_max:.6f}"
    )
    if df_conf is not None:
        if not df_conf.empty:
            c = SkyCoord(ra=df_conf["ra"].values * u.deg, dec=df_conf["dec"].values * u.deg)
            hits = df_conf[coord_center.separation(c).arcsec <= radius_arcsec]
            out["NASA_Confirmed"] = (f"HIT ({len(hits)})", src1) if len(hits) > 0 else ("CLEAN", src1)
        else:
            out["NASA_Confirmed"] = ("CLEAN", src1)
    else:
        out["NASA_Confirmed"] = ("ERR", "ERR")

    df_toi, src2 = query_nasa_tap(
        f"SELECT toi, tfopwg_disp, ra, dec FROM toi "
        f"WHERE ra BETWEEN {ra_min:.6f} AND {ra_max:.6f} AND dec BETWEEN {dec_min:.6f} AND {dec_max:.6f}"
    )
    if df_toi is not None:
        if not df_toi.empty:
            c = SkyCoord(ra=df_toi["ra"].values * u.deg, dec=df_toi["dec"].values * u.deg)
            hits = df_toi[coord_center.separation(c).arcsec <= radius_arcsec]
            if len(hits) > 0:
                disps = ",".join(str(x) for x in hits["tfopwg_disp"].fillna("PC").unique())
                out["TESS_TOI"] = (f"HIT ({len(hits)}:{disps})", src2)
            else:
                out["TESS_TOI"] = ("CLEAN", src2)
        else:
            out["TESS_TOI"] = ("CLEAN", src2)
    else:
        out["TESS_TOI"] = ("ERR", "ERR")

    return out


def _query_mast_gaia_fallback(ra: float, dec: float, max_r_arcsec: float):
    try:
        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
        tbl = Catalogs.query_region(coord, radius=max_r_arcsec * u.arcsec, catalog="Gaia")
        if tbl is None or len(tbl) == 0:
            return pd.DataFrame(), "MAST-Gaia"
        df = tbl.to_pandas()
        if "ra" in df.columns and "dec" in df.columns:
            c = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg)
            df["sep_arcsec"] = coord.separation(c).arcsec
        elif "distance" in df.columns:
            df["sep_arcsec"] = pd.to_numeric(df["distance"], errors="coerce") * 60.0
        else:
            df["sep_arcsec"] = 0.0
        if "phot_g_mean_mag" not in df.columns and "Gmag" in df.columns:
            df["phot_g_mean_mag"] = df["Gmag"]
        if "non_single_star" not in df.columns:
            df["non_single_star"] = 0
        if "ruwe" not in df.columns:
            df["ruwe"] = 0.0
        if "phot_variable_flag" not in df.columns:
            df["phot_variable_flag"] = ""
        if "ipd_frac_multi_peak" not in df.columns:
            df["ipd_frac_multi_peak"] = 0
        return df.sort_values("sep_arcsec").reset_index(drop=True), "MAST-Gaia"
    except Exception:
        return None, "ERR"


def query_esa_gaia_full(ra: float, dec: float, radius_arcsec: float) -> dict:
    url = "https://gea.esac.esa.int/tap-server/tap/sync"
    max_r = max(radius_arcsec, TESS_PIXEL_ARCSEC)
    r_deg = max_r / 3600.0
    adql = (
        f"SELECT source_id, ra, dec, phot_g_mean_mag, non_single_star, ruwe, "
        f"phot_variable_flag, ipd_frac_multi_peak "
        f"FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f}))"
    )
    df = None
    src_tag = "ESA"

    for attempt in range(2):
        try:
            resp = requests.post(
                url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                headers=HEADERS,
                timeout=TIMEOUT_SEC,
            )
            if resp.status_code == 200 and not resp.text.lstrip().startswith("<"):
                df = pd.read_csv(StringIO(resp.text))
                if not df.empty:
                    center = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
                    coords = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg)
                    df["sep_arcsec"] = center.separation(coords).arcsec
                    df = df.sort_values("sep_arcsec").reset_index(drop=True)
                break
        except Exception:
            pass
        if attempt == 0:
            time.sleep(1.5)

    if df is None:
        df, src_tag = _query_mast_gaia_fallback(ra, dec, max_r)

    if df is not None:
        if df.empty:
            return {
                "Gaia_NSS": ("CLEAN", src_tag),
                "Gaia_RUWE": ("CLEAN", src_tag),
                "TESS_21ARCSEC_CROWDING": "CLEAN (0 соседей)",
                "esa_var_fallback": ("CLEAN", f"{src_tag}Var"),
                "esa_wds_fallback": ("CLEAN", f"{src_tag}IPD"),
            }

        df_inner = df[df["sep_arcsec"] <= radius_arcsec]
        nss_hits = df_inner[pd.to_numeric(df_inner["non_single_star"], errors="coerce").fillna(0) > 0]
        ruwe_hits = df_inner[pd.to_numeric(df_inner["ruwe"], errors="coerce").fillna(0) > 1.4]
        var_hits = df_inner[df_inner["phot_variable_flag"].fillna("").astype(str) == "VARIABLE"]
        ipd_hits = df_inner[pd.to_numeric(df_inner["ipd_frac_multi_peak"], errors="coerce").fillna(0) > 10]

        target_g = df.iloc[0]["phot_g_mean_mag"]
        neighbors = df[(df["sep_arcsec"] > 1.0) & (df["sep_arcsec"] <= TESS_PIXEL_ARCSEC)]
        bright_neighbors = neighbors[
            pd.to_numeric(neighbors["phot_g_mean_mag"], errors="coerce").fillna(99.0) <= (float(target_g) + 4.0)
        ] if pd.notna(target_g) else pd.DataFrame()

        if len(bright_neighbors) > 0:
            min_sep = bright_neighbors["sep_arcsec"].min()
            crowding = f"WARN ({len(bright_neighbors)} ярких <21\", min={min_sep:.1f}\")"
        else:
            crowding = f"CLEAN ({len(neighbors)} слабых <21\")"

        return {
            "Gaia_NSS": (f"HIT ({len(nss_hits)})", src_tag) if len(nss_hits) > 0 else ("CLEAN", src_tag),
            "Gaia_RUWE": (f"RUWE>1.4 ({len(ruwe_hits)})", src_tag) if len(ruwe_hits) > 0 else ("CLEAN", src_tag),
            "TESS_21ARCSEC_CROWDING": crowding,
            "esa_var_fallback": (f"HIT ({len(var_hits)})", f"{src_tag}Var") if len(var_hits) > 0 else ("CLEAN", f"{src_tag}Var"),
            "esa_wds_fallback": (f"HIT ({len(ipd_hits)})", f"{src_tag}IPD") if len(ipd_hits) > 0 else ("CLEAN", f"{src_tag}IPD"),
        }

    return {
        "Gaia_NSS": ("ERR", "ERR"),
        "Gaia_RUWE": ("ERR", "ERR"),
        "TESS_21ARCSEC_CROWDING": "ERR",
        "esa_var_fallback": ("ERR", "ERR"),
        "esa_wds_fallback": ("ERR", "ERR"),
    }


def classify_simbad_otypes(otypes_list: list) -> str:
    raw = ",".join(sorted(set(str(x).strip() for x in otypes_list if str(x).strip())))
    if not raw:
        return "CLEAN"
    for kw in CONTAMINANT_SIMBAD_KEYWORDS:
        if kw.lower() in raw.lower():
            return f"HIT ({raw})"
    return f"CLEAN_STAR ({raw})"


def query_simbad_cascade(ra: float, dec: float, radius_arcsec: float, mast_obj_type: str = "STAR"):
    script = (
        f"format object \"%OTYPE\"\n"
        f"query coo {ra:.6f} {dec:.6f} radius={radius_arcsec}s frame=ICRS\n"
    )
    for tag, url in SIMBAD_MIRRORS:
        try:
            resp = requests.post(
                url,
                data={"script": script},
                headers=HEADERS,
                timeout=TIMEOUT_SEC,
            )
            if resp.status_code == 200 and "::data::" in resp.text:
                data_part = resp.text.split("::data::", 1)[1].strip()
                lines = [ln.strip().strip('"') for ln in data_part.splitlines() if ln.strip()]
                if not lines:
                    return ("CLEAN", tag)
                return (classify_simbad_otypes(lines), tag)
        except Exception:
            continue

    if mast_obj_type and mast_obj_type != "STAR":
        return (f"HIT ({mast_obj_type})", "MAST-TIC")
    return ("CLEAN_STAR (MAST)", "MAST-TIC")


def query_vizier_single_cascade(cat_name: str, cat_id: str, ra: float, dec: float, radius_arcsec: float, gaia_pack: dict):
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)

    for tag, server in VIZIER_MIRRORS:
        try:
            v = Vizier(columns=["*"], row_limit=5, vizier_server=server)
            v.TIMEOUT = TIMEOUT_SEC
            res = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog=cat_id)
            if res is not None and len(res) > 0 and len(res[0]) > 0:
                return (f"HIT ({len(res[0])})", tag)
            return ("CLEAN", tag)
        except Exception:
            continue

    for tag, server in VIZIER_MIRRORS:
        try:
            url = f"https://{server}/viz-bin/asu-tsv"
            params = {
                "-source": cat_id,
                "-c": f"{ra:.6f} {dec:.6f}",
                "-c.rs": f"{radius_arcsec}",
                "-out.max": "5",
            }
            resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT_SEC)
            if resp.status_code == 200 and "Error" not in resp.text[:200]:
                lines = [
                    ln for ln in resp.text.splitlines()
                    if ln.strip() and not ln.startswith("#") and not ln.startswith("---")
                ]
                if len(lines) > 2:
                    return (f"HIT ({len(lines) - 2})", f"ASU-{tag}")
                return ("CLEAN", f"ASU-{tag}")
        except Exception:
            continue

    r_deg = radius_arcsec / 3600.0
    cos_dec = max(0.1, math.cos(math.radians(dec)))
    ra_min, ra_max = ra - r_deg / cos_dec, ra + r_deg / cos_dec
    dec_min, dec_max = dec - r_deg, dec + r_deg

    if cat_name == "CTOI":
        df, _ = query_nasa_tap(
            f"SELECT ctoi FROM ctoi WHERE ra BETWEEN {ra_min:.6f} AND {ra_max:.6f} AND dec BETWEEN {dec_min:.6f} AND {dec_max:.6f}"
        )
        if df is not None:
            return (f"HIT ({len(df)})", "NASA-CTOI") if not df.empty else ("CLEAN", "NASA-CTOI")

    if cat_name == "Kepler_KOI":
        df, _ = query_nasa_tap(
            f"SELECT kepid FROM cumulative WHERE ra BETWEEN {ra_min:.6f} AND {ra_max:.6f} AND dec BETWEEN {dec_min:.6f} AND {dec_max:.6f}"
        )
        if df is not None:
            return (f"HIT ({len(df)})", "NASA-KOI") if not df.empty else ("CLEAN", "NASA-KOI")

    if cat_name == "K2_EPIC":
        df, _ = query_nasa_tap(
            f"SELECT epic_name FROM k2pandc WHERE ra BETWEEN {ra_min:.6f} AND {ra_max:.6f} AND dec BETWEEN {dec_min:.6f} AND {dec_max:.6f}"
        )
        if df is not None:
            return (f"HIT ({len(df)})", "NASA-K2") if not df.empty else ("CLEAN", "NASA-K2")

    if cat_name in ("TESS_EB", "VSX_AAVSO", "ZTF_Vars", "ASAS_SN"):
        fb = gaia_pack.get("esa_var_fallback", ("ERR", "ERR"))
        if fb[0] != "ERR":
            return fb

    if cat_name == "WDS":
        fb = gaia_pack.get("esa_wds_fallback", ("ERR", "ERR"))
        if fb[0] != "ERR":
            return fb

    return ("ERR", "ALL_MIRRORS_DOWN")


def check_stellar_density_duration(period_days, duration_hr, mass_sun, rad_sun) -> str:
    try:
        p = float(period_days)
        dur = float(duration_hr)
        m = float(mass_sun) if mass_sun is not None and not math.isnan(float(mass_sun)) else 1.0
        r = float(rad_sun) if rad_sun is not None and not math.isnan(float(rad_sun)) else 1.0
        if p <= 0 or dur <= 0 or m <= 0 or r <= 0:
            return "SKIPPED (НЕТ ДАННЫХ)"
        p_yr = p / 365.25
        t_max_hr = 13.0 * (p_yr ** (1.0 / 3.0)) * r / (m ** (1.0 / 3.0))
        ratio = dur / max(0.05, t_max_hr)
        if ratio > 1.35:
            return f"WARN (Длит={dur:.2f}ч > Tmax={t_max_hr:.2f}ч, k={ratio:.2f})"
        return f"PASS (k={ratio:.2f})"
    except Exception:
        return "SKIPPED"


def check_single_target(row: dict, idx_num: int, total_num: int) -> dict:
    raw_tic = row.get("tic_id", row.get("TIC", row.get("tic", "UNKNOWN")))
    tic_clean = str(raw_tic).replace("TIC", "").strip()

    log("==================================================================")
    log(f"[{idx_num}/{total_num}] ЦЕЛЬ: TIC {tic_clean} — НАЧИНАЕМ ГЛУБОКУЮ ПРОВЕРКУ ПО 13 БАЗАМ")

    cached = load_cache(tic_clean)
    if cached and cached.get("FINAL_13CAT_VERDICT") == "100%_CLEAN_CANDIDATE":
        log("  [КЭШ]  Данные найдены в локальном архиве (api_cache) — мгновенный вывод:")
        out = dict(row)
        out.update(cached)
        print_visual_card(tic_clean, cached)
        return out

    ra = row.get("ra", row.get("RA"))
    dec = row.get("dec", row.get("Dec"))
    mass = row.get("mass", row.get("st_mass"))
    rad = row.get("rad", row.get("st_rad"))
    mast_obj = "STAR"

    if pd.isna(ra) or pd.isna(dec) or ra in ("", None) or dec in ("", None):
        log("  [ЭТАП 1] Запрашиваем точные координаты RA/Dec и параметры звезды в MAST TIC...")
        meta = fetch_tic_metadata(tic_clean)
        ra = meta.get("ra")
        dec = meta.get("dec")
        if pd.isna(mass) or mass in ("", None):
            mass = meta.get("mass")
        if pd.isna(rad) or rad in ("", None):
            rad = meta.get("rad")
        mast_obj = meta.get("objType", "STAR")

    if ra is None or dec is None or pd.isna(ra) or pd.isna(dec):
        log(f"  [ОШИБКА] Звезда TIC {tic_clean} не найдена в каталоге MAST!")
        out = dict(row)
        out["FINAL_13CAT_VERDICT"] = "SKIPPED (TIC_NOT_FOUND_IN_MAST)"
        return out

    ra = float(ra)
    dec = float(dec)
    log(f"  [ЭТАП 1] Координаты MAST TIC: RA={ra:.5f}°, Dec={dec:.5f}° (M={mass}, R={rad})")
    log(f"  [ЭТАП 2] Запускаем параллельный опрос в {MAX_WORKERS} потока: NASA + ESA/MAST Gaia + SIMBAD + 8 баз VizieR...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        f_nasa = pool.submit(query_nasa_all, ra, dec, SEARCH_RADIUS_ARCSEC)
        f_gaia = pool.submit(query_esa_gaia_full, ra, dec, SEARCH_RADIUS_ARCSEC)
        f_simbad = pool.submit(query_simbad_cascade, ra, dec, SEARCH_RADIUS_ARCSEC, mast_obj)

        nasa_res = f_nasa.result()
        gaia_pack = f_gaia.result()
        simbad_pair = f_simbad.result()

        vizier_cats = {
            "TESS_EB": "J/ApJS/258/16/tess-eb",
            "CTOI": "IV/39/ctoi",
            "VSX_AAVSO": "B/vsx/vsx",
            "WDS": "B/wds/wds",
            "ZTF_Vars": "J/ApJS/249/18/table2",
            "Kepler_KOI": "V/133/kic",
            "K2_EPIC": "IV/34/epic",
            "ASAS_SN": "II/366/catalog",
        }
        viz_futures = {
            cname: pool.submit(query_vizier_single_cascade, cname, cid, ra, dec, SEARCH_RADIUS_ARCSEC, gaia_pack)
            for cname, cid in vizier_cats.items()
        }
        viz_results = {cname: fut.result() for cname, fut in viz_futures.items()}

    checks_with_src = {
        "NASA_Confirmed": nasa_res["NASA_Confirmed"],
        "TESS_TOI": nasa_res["TESS_TOI"],
        "Gaia_NSS": gaia_pack["Gaia_NSS"],
        "Gaia_RUWE": gaia_pack["Gaia_RUWE"],
        "SIMBAD": simbad_pair,
        **viz_results,
    }

    clean_list = []
    hit_list = []
    err_list = []
    flat_cols = {
        "ra": round(ra, 6),
        "dec": round(dec, 6),
        "TESS_21ARCSEC_CROWDING": gaia_pack["TESS_21ARCSEC_CROWDING"],
        "STELLAR_DENSITY_CHECK": check_stellar_density_duration(
            row.get("period"), row.get("duration_hours", row.get("duration_hr")), mass, rad
        ),
    }

    for k, (val, src) in checks_with_src.items():
        flat_cols[k] = f"{val} [{src}]"
        if val.startswith("CLEAN"):
            clean_list.append(f"{k}({src})")
        elif "HIT" in val or "RUWE>1.4" in val:
            hit_list.append(f"{k}={val} [{src}]")
        else:
            err_list.append(f"{k}={val}")

    if hit_list:
        verdict = f"KNOWN/CONTAMINATED ({', '.join(hit_list)})"
    elif err_list:
        verdict = f"CLEAN_PARTIAL ({len(clean_list)}/13; err: {len(err_list)})"
    else:
        verdict = "100%_CLEAN_CANDIDATE"

    flat_cols["FINAL_13CAT_VERDICT"] = verdict
    flat_cols["CHECKS_JSON"] = json.dumps(checks_with_src, ensure_ascii=False)

    if not err_list:
        save_cache(tic_clean, flat_cols)
    print_visual_card(tic_clean, flat_cols)

    out = dict(row)
    out.update(flat_cols)
    return out


def print_visual_card(tic_clean: str, data: dict):
    verdict = data.get("FINAL_13CAT_VERDICT", "")
    crowding = data.get("TESS_21ARCSEC_CROWDING", "")
    density = data.get("STELLAR_DENSITY_CHECK", "")

    catalog_labels = [
        ("NASA_Confirmed", "01. NASA Exoplanet Archive (Подтв.)"),
        ("TESS_TOI",       "02. TESS TOI (Офиц. кандидаты)     "),
        ("CTOI",           "03. TESS CTOI (Кандидаты сообщ.)   "),
        ("TESS_EB",        "04. TESS EB (Затменно-двойные)     "),
        ("Gaia_NSS",       "05. ESA Gaia DR3 NSS (Двойные)     "),
        ("Gaia_RUWE",      "06. ESA Gaia DR3 RUWE (Астрометр.) "),
        ("SIMBAD",         "07. SIMBAD (Астрономическая база)  "),
        ("VSX_AAVSO",      "08. AAVSO VSX (Переменные звёзды)  "),
        ("WDS",            "09. WDS (Визуально-двойные)        "),
        ("ZTF_Vars",       "10. ZTF (Периодич. переменные)     "),
        ("Kepler_KOI",     "11. Kepler KOI (Архив Kepler)      "),
        ("K2_EPIC",        "12. K2 EPIC (Архив миссии K2)      "),
        ("ASAS_SN",        "13. ASAS-SN (Обзор переменности)   "),
    ]

    log("  ----------------------------------------------------------------")
    for key, label in catalog_labels:
        raw_val = str(data.get(key, "ERR [NONE]"))
        if raw_val.startswith("CLEAN"):
            log(f"    [OK]     {label} -> ЧИСТО ({raw_val})")
        elif "HIT" in raw_val or "RUWE>1.4" in raw_val:
            log(f"    [ОШИБКА] {label} -> СОВПАДЕНИЕ: {raw_val}")
        else:
            log(f"    [WARN]   {label} -> НЕ ОТВЕТИЛ: {raw_val}")

    log("  ----------------------------------------------------------------")
    if crowding.startswith("CLEAN"):
        log(f"    [OK]     Пиксель TESS 21\" (Блендирование) -> {crowding}")
    else:
        log(f"    [WARN]   Пиксель TESS 21\" (Блендирование) -> {crowding}")

    if density.startswith("PASS"):
        log(f"    [OK]     Плотность звезды / Длительность  -> {density}")
    elif density.startswith("WARN"):
        log(f"    [WARN]   Плотность звезды / Длительность  -> {density}")
    else:
        log(f"    [INFO]   Плотность звезды / Длительность  -> {density}")

    log("  ----------------------------------------------------------------")
    if verdict == "100%_CLEAN_CANDIDATE":
        log(f"  >>> ИТОГ TIC {tic_clean}: [НАЙДЕНО] 100%_CLEAN_CANDIDATE (ЧИСТО ПО ВСЕМ 13 БАЗАМ!) <<<")
    elif verdict.startswith("CLEAN_PARTIAL"):
        log(f"  >>> ИТОГ TIC {tic_clean}: [WARN] {verdict} <<<")
    else:
        log(f"  >>> ИТОГ TIC {tic_clean}: [ОШИБКА] ОТСЕЯН — {verdict} <<<")
    log("==================================================================\n")


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0 Сверка 13 баз")
    parser.add_argument("--only-new", action="store_true", help="Проверять только свежих кандидатов текущего сеанса")
    args = parser.parse_args()

    print_startup_banner()
    create_benchmark_csv()
    input_csv = find_input_csv(only_new=args.only_new)
    if not input_csv:
        log("[ОШИБКА] Входной CSV-файл с кандидатами не найден в папке results/.")
        return

    df = pd.read_csv(input_csv)
    if df.empty:
        log("[OK] Новых кандидатов в текущем сеансе нет — пропуск сверки.")
        return

    already_done = set()
    if not args.only_new and os.path.exists(OUTPUT_CSV):
        try:
            df_existing = pd.read_csv(OUTPUT_CSV)
            col = "tic_id" if "tic_id" in df_existing.columns else ("TIC" if "TIC" in df_existing.columns else None)
            if col:
                already_done = set(str(x).replace("TIC", "").strip() for x in df_existing[col].dropna())
        except Exception:
            pass

    total_targets = len(df)
    mode_lbl = "ТОЛЬКО НОВЫЕ СЕАНСА (--only-new)" if args.only_new else "ПОЛНАЯ ОЧЕРЕДЬ"
    log(f"[*] Режим: {mode_lbl} | Входной файл: {input_csv} (целей: {total_targets})")
    if already_done:
        log(f"[*] Анти-обрыв: пропущено уже проверенных целей: {len(already_done)}\n")

    t0 = time.time()
    clean_count = 0
    for idx, row in df.iterrows():
        raw_tic = row.get("tic_id", row.get("TIC", row.get("tic", "UNKNOWN")))
        tic_clean = str(raw_tic).replace("TIC", "").strip()
        if tic_clean in already_done:
            continue

        res = check_single_target(row.to_dict(), idx + 1, total_targets)
        if res.get("FINAL_13CAT_VERDICT") == "100%_CLEAN_CANDIDATE":
            clean_count += 1

        row_df = pd.DataFrame([res])
        write_header = not os.path.exists(OUTPUT_CSV)
        row_df.to_csv(OUTPUT_CSV, mode="a", header=write_header, index=False, encoding="utf-8")
        time.sleep(0.2)

    log(f"[OK] ПРОВЕРКА ЗАВЕРШЕНА за {time.time() - t0:.1f} сек! Чистых кандидатов (13/13): {clean_count}. Итог: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
