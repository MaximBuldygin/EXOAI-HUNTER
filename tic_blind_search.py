import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import io
import json
import os
import re
import sys
import threading
import time
import warnings

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FITS_CACHE_DIR = os.path.join(BASE_DIR, "fits_cache")
NPZ_CACHE_DIR = os.path.join(BASE_DIR, "npz_cache")
SECTOR_CACHE_DIR = os.path.join(BASE_DIR, "sector_cache")
META_CACHE_FILE = os.path.join(BASE_DIR, "tic_meta_cache.json")
SCANNED_FILE = os.path.join(BASE_DIR, "scanned_tics.txt")
CANDIDATES_CSV = os.path.join(RESULTS_DIR, "blind_candidates.csv")
SESSION_NEW_CSV = os.path.join(RESULTS_DIR, "session_new_candidates.csv")
MODEL_V4_PATH = os.path.join(BASE_DIR, "transit_model_v4.pth")
MODEL_V3_PATH = os.path.join(BASE_DIR, "transit_model_v3.pth")
MODEL_V2_PATH = os.path.join(BASE_DIR, "transit_model_v2.pth")
MODEL_V1_PATH = os.path.join(BASE_DIR, "transit_model.pth")

for d in (RESULTS_DIR, FITS_CACHE_DIR, NPZ_CACHE_DIR, SECTOR_CACHE_DIR):
    os.makedirs(d, exist_ok=True)

PRINT_LOCK = threading.Lock()
META_LOCK = threading.Lock()
VIZIER_SEM = threading.Semaphore(4)


def safe_print(msg):
    with PRINT_LOCK:
        try:
            if sys.stdout and not sys.stdout.closed:
                sys.stdout.write(str(msg) + "\n")
                sys.stdout.flush()
        except Exception:
            pass


def build_http_session():
    session = requests.Session()
    retries = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "EXOAI-HUNTER/4.0 (Python requests)"})
    return session


HTTP_SESSION = build_http_session()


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
    model_path = None
    for p in (MODEL_V4_PATH, MODEL_V3_PATH, MODEL_V2_PATH, MODEL_V1_PATH):
        if os.path.exists(p):
            model_path = p
            break
    if not model_path:
        return None, device, "нет файла весов"
    try:
        model = TransitNet().to(device)
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
        model.eval()
        return model, device, os.path.basename(model_path)
    except Exception as e:
        return None, device, f"ошибка ({e})"


def load_scanned_tics():
    if not os.path.exists(SCANNED_FILE):
        return set()
    with open(SCANNED_FILE, "r", encoding="utf-8", errors="ignore") as f:
        return {line.strip() for line in f if line.strip()}


def mark_scanned(tic_id):
    with open(SCANNED_FILE, "a", encoding="utf-8") as f:
        f.write(f"{tic_id}\n")


def load_meta_cache():
    if not os.path.exists(META_CACHE_FILE):
        return {}
    try:
        with open(META_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_meta_cache(cache_dict):
    with META_LOCK:
        try:
            with open(META_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(cache_dict, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def _query_vizier_chunk(chunk):
    tic_expr = ",".join(str(x) for x in chunk)
    parsed = {}
    with VIZIER_SEM:
        try:
            resp = HTTP_SESSION.post(
                "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
                data={
                    "-source": "IV/39/tic82",
                    "-out": "TIC,Rad,Teff,Tmag",
                    "-out.max": "200",
                    "TIC": tic_expr,
                },
                timeout=(6, 15),
            )
            if resp.status_code == 200 and resp.text:
                for line in resp.text.splitlines():
                    line_s = line.strip()
                    if not line_s or line_s.startswith("#") or line_s.startswith("-") or line_s.startswith("TIC"):
                        continue
                    parts = line_s.split("\t")
                    if len(parts) >= 2 and parts[0].strip().isdigit():
                        tid_k = str(int(parts[0].strip()))
                        try:
                            r_val = float(parts[1].strip()) if parts[1].strip() else None
                        except ValueError:
                            r_val = None
                        try:
                            teff_val = float(parts[2].strip()) if len(parts) > 2 and parts[2].strip() else None
                        except ValueError:
                            teff_val = None
                        try:
                            tmag_val = float(parts[3].strip()) if len(parts) > 3 and parts[3].strip() else None
                        except ValueError:
                            tmag_val = None
                        entry = {"r_star": r_val}
                        if teff_val is not None:
                            entry["teff"] = teff_val
                        if tmag_val is not None:
                            entry["tmag"] = tmag_val
                        parsed[tid_k] = entry
        except Exception:
            pass
    return parsed


def batch_filter_giants(tic_list, max_r_star=3.5):
    meta = load_meta_cache()
    missing = [tid for tid in tic_list if str(tid) not in meta or "r_star" not in meta[str(tid)]]

    if missing:
        chunks = [missing[i:i + 100] for i in range(0, len(missing), 100)]
        with ThreadPoolExecutor(max_workers=4) as v_pool:
            for chunk_res in v_pool.map(_query_vizier_chunk, chunks):
                for tid_k, entry in chunk_res.items():
                    cur = meta.get(tid_k, {})
                    cur.update(entry)
                    meta[tid_k] = cur
        save_meta_cache(meta)

    kept = []
    skipped_giants = []
    for tid in tic_list:
        info = meta.get(str(tid), {})
        r_star = info.get("r_star")
        if isinstance(r_star, (int, float)) and r_star > max_r_star:
            skipped_giants.append((str(tid), float(r_star)))
        else:
            kept.append(str(tid))
    return kept, skipped_giants


def gpu_fast_detrend(flux, device, window=101):
    n = len(flux)
    if n < window:
        med = np.median(flux)
        return (flux / med) - 1.0 if med != 0 else flux - 1.0
    t_flux = torch.tensor(flux, dtype=torch.float32, device=device).view(1, 1, -1)
    pad = window // 2
    padded = torch.nn.functional.pad(t_flux, (pad, pad), mode="reflect")
    smooth = torch.nn.functional.avg_pool1d(padded, kernel_size=window, stride=1)
    trend = smooth.view(-1).cpu().numpy()[:n]
    trend = np.where(trend == 0, 1.0, trend)
    return (flux / trend) - 1.0


def ai_predict_transit(model, device, phase_flux):
    if model is None or len(phase_flux) < 32:
        return 0.5
    x = np.asarray(phase_flux, dtype=np.float32)
    std = np.std(x)
    if std > 0:
        x = (x - np.median(x)) / std
    if len(x) != 201:
        x = np.interp(np.linspace(0, 1, 201), np.linspace(0, 1, len(x)), x).astype(np.float32)
    tensor_x = torch.tensor(x, dtype=torch.float32, device=device).view(1, 1, -1)
    with torch.no_grad():
        logits = model(tensor_x)
        prob = torch.sigmoid(logits).item()
    return float(prob)


def fetch_sector_tics(sector):
    cache_file = os.path.join(SECTOR_CACHE_DIR, f"sector_{int(sector)}_tics.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list) and len(cached) > 0:
                return cached
        except Exception:
            pass

    payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "target_name",
            "filters": [
                {"paramName": "obs_collection", "values": ["TESS"]},
                {"paramName": "dataproduct_type", "values": ["timeseries"]},
                {"paramName": "sequence_number", "values": [int(sector)]},
                {"paramName": "provenance_name", "values": ["SPOC"]},
            ],
        },
    }
    try:
        resp = HTTP_SESSION.post(
            "https://mast.stsci.edu/api/v0/invoke",
            data={"request": json.dumps(payload)},
            timeout=(8, 25),
        )
        if resp.status_code == 200:
            js = resp.json()
            rows = js.get("data", [])
            tics = []
            seen = set()
            for r in rows:
                s = str(r.get("target_name", "")).strip()
                if s.isdigit():
                    tid = str(int(s))
                    if tid not in seen:
                        seen.add(tid)
                        tics.append(tid)
            if tics:
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(tics, f)
                return tics
    except Exception:
        pass

    from astroquery.mast import Observations
    obs = Observations.query_criteria(
        obs_collection="TESS",
        dataproduct_type="timeseries",
        sequence_number=int(sector),
    )
    if obs is None or len(obs) == 0:
        return []
    df = obs.to_pandas()
    if "target_name" not in df.columns:
        return []
    tics = []
    seen = set()
    for val in df["target_name"]:
        s = str(val).strip()
        if s.isdigit():
            tid = str(int(s))
            if tid not in seen:
                seen.add(tid)
                tics.append(tid)
    if tics:
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(tics, f)
        except Exception:
            pass
    return tics


def query_mast_lc_uris(tic_id, max_sectors=12):
    payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obsid,obs_id,sequence_number,provenance_name,dataURL",
            "filters": [
                {"paramName": "obs_collection", "values": ["TESS"]},
                {"paramName": "dataproduct_type", "values": ["timeseries"]},
                {"paramName": "target_name", "values": [str(tic_id)]},
            ],
        },
    }
    resp = HTTP_SESSION.post(
        "https://mast.stsci.edu/api/v0/invoke",
        data={"request": json.dumps(payload)},
        timeout=(7, 18),
    )
    resp.raise_for_status()
    rows = resp.json().get("data", [])
    if not rows:
        return []

    spoc_rows = [r for r in rows if str(r.get("provenance_name", "")).upper() == "SPOC"]
    use_rows = spoc_rows if spoc_rows else rows
    use_rows.sort(key=lambda r: int(r.get("sequence_number") or 0))
    use_rows = use_rows[-max_sectors:]

    uris = []
    for r in use_rows:
        sec = r.get("sequence_number")
        data_url = str(r.get("dataURL") or "").strip()
        if data_url.endswith("_lc.fits"):
            uris.append((data_url, sec))
            continue

        obsid = r.get("obsid")
        if obsid is None:
            continue
        p_req = {
            "service": "Mast.Caom.Products",
            "format": "json",
            "params": {"obsid": int(obsid)},
        }
        pr = HTTP_SESSION.post(
            "https://mast.stsci.edu/api/v0/invoke",
            data={"request": json.dumps(p_req)},
            timeout=(7, 18),
        )
        if pr.status_code != 200:
            continue
        for p_item in pr.json().get("data", []):
            uri = str(p_item.get("dataURI") or "").strip()
            if uri.endswith("_lc.fits"):
                uris.append((uri, sec))
                break
    return uris


def parse_fits_bytes(raw_bytes):
    from astropy.io import fits

    with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
        header0 = hdul[0].header
        sector = header0.get("SECTOR", None)
        data = hdul[1].data
        cols = [c.upper() for c in data.columns.names]
        t = np.asarray(data["TIME"], dtype=np.float64)
        if "PDCSAP_FLUX" in cols:
            f = np.asarray(data["PDCSAP_FLUX"], dtype=np.float64)
        elif "SAP_FLUX" in cols:
            f = np.asarray(data["SAP_FLUX"], dtype=np.float64)
        else:
            return None, None, sector

        if "QUALITY" in cols:
            qual = np.asarray(data["QUALITY"], dtype=np.int32)
            good = (qual == 0)
        else:
            good = np.ones(len(t), dtype=bool)

        mask = good & np.isfinite(t) & np.isfinite(f) & (f > 0)
        t, f = t[mask], f[mask]
        if len(t) < 100:
            return None, None, sector
        med = np.nanmedian(f)
        if not np.isfinite(med) or med <= 0:
            return None, None, sector
        f = f / med
        return t, f, sector


def download_and_stitch_tic(tic_id, max_sectors=12):
    npz_path = os.path.join(NPZ_CACHE_DIR, f"TIC_{tic_id}.npz")
    if os.path.exists(npz_path):
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                t_cat = data["t"]
                f_cat = data["f"]
                sec_str = str(data["secs"].item())
            if len(t_cat) >= 100:
                return t_cat, f_cat, sec_str, True
        except Exception:
            pass

    try:
        uris = query_mast_lc_uris(tic_id, max_sectors=max_sectors)
    except Exception:
        uris = []

    if not uris:
        return None, None, "", False

    times_all = []
    fluxes_all = []
    sectors_used = []

    for uri, sec_hint in uris:
        fname = os.path.basename(uri.split("?")[0])
        local_fits = os.path.join(FITS_CACHE_DIR, fname) if fname else ""
        raw_bytes = None

        if local_fits and os.path.exists(local_fits) and os.path.getsize(local_fits) > 1024:
            try:
                with open(local_fits, "rb") as fb:
                    raw_bytes = fb.read()
            except Exception:
                raw_bytes = None

        if raw_bytes is None:
            dl_url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={uri}"
            for attempt in range(2):
                try:
                    r = HTTP_SESSION.get(dl_url, timeout=(8, 22))
                    if r.status_code == 200 and len(r.content) > 1024:
                        raw_bytes = r.content
                        if local_fits:
                            try:
                                with open(local_fits, "wb") as fb:
                                    fb.write(raw_bytes)
                            except Exception:
                                pass
                        break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.5)

        if raw_bytes is None:
            continue

        try:
            t, f, sec_hdr = parse_fits_bytes(raw_bytes)
            if t is not None and len(t) >= 100:
                times_all.append(t)
                fluxes_all.append(f)
                sec_val = sec_hdr if sec_hdr is not None else sec_hint
                if sec_val is not None:
                    sectors_used.append(f"S{int(sec_val)}")
        except Exception:
            continue

    if not times_all:
        return None, None, "", False

    t_cat = np.concatenate(times_all)
    f_cat = np.concatenate(fluxes_all)
    order = np.argsort(t_cat)
    t_cat = t_cat[order]
    f_cat = f_cat[order]

    sec_str = "+".join(dict.fromkeys(sectors_used)) if sectors_used else f"N{len(times_all)}"

    try:
        np.savez_compressed(npz_path, t=t_cat, f=f_cat, secs=np.array(sec_str))
    except Exception:
        pass

    return t_cat, f_cat, sec_str, False


def bin_lightcurve_fast(t, f, max_points=25000):
    n = len(t)
    if n <= max_points:
        return t, f
    step = int(np.ceil(n / max_points))
    trim = (n // step) * step
    t_b = t[:trim].reshape(-1, step).mean(axis=1)
    f_b = f[:trim].reshape(-1, step).mean(axis=1)
    return t_b, f_b


def compute_adaptive_bls_grid(baseline_days, n_secs, stage=1):
    if stage == 1:
        if baseline_days > 180.0 or n_secs >= 4:
            return 4.5, 120000
        elif baseline_days > 50.0 or n_secs >= 2:
            return 3.5, 100000
        return 2.5, 85000
    else:
        if baseline_days > 300.0 or n_secs >= 6:
            return 10.0, 160000
        return 7.5, 130000


def run_bls_stage(t, det_flux, min_p, max_p, durations_hours, frequency_factor=2.5, max_freqs=90000):
    from astropy.timeseries import BoxLeastSquares

    if max_p <= min_p + 0.1:
        return None

    bls = BoxLeastSquares(t, det_flux)

    max_allowed_dur_days = min_p * 0.85
    durations = np.array([d / 24.0 for d in durations_hours if (d / 24.0) < max_allowed_dur_days], dtype=np.float64)
    if len(durations) == 0:
        durations = np.array([min_p * 0.15, min_p * 0.30, min_p * 0.50], dtype=np.float64)

    periods = bls.autoperiod(
        durations,
        minimum_period=min_p,
        maximum_period=max_p,
        frequency_factor=frequency_factor,
    )
    if len(periods) > max_freqs:
        f_min = 1.0 / max_p
        f_max = 1.0 / min_p
        freqs_uniform = np.linspace(f_min, f_max, max_freqs)
        periods = 1.0 / freqs_uniform[::-1]

    res = bls.power(periods, durations)
    best_idx = int(np.argmax(res.power))
    period = float(res.period[best_idx])
    t0 = float(res.transit_time[best_idx])
    dur = float(res.duration[best_idx])
    depth = float(res.depth[best_idx])
    depth_snr = float(res.depth_snr[best_idx]) if hasattr(res, "depth_snr") else 0.0

    if depth <= 0 or period <= 0:
        return None

    phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    in_tr = np.abs(phase) < (dur / (2.0 * period))
    out_tr = ~in_tr

    if np.sum(in_tr) < 5 or np.sum(out_tr) < 20:
        return None

    sigma_out = float(np.std(det_flux[out_tr]))
    if sigma_out <= 0:
        return None

    calc_snr = (depth / sigma_out) * np.sqrt(np.sum(in_tr))
    snr = max(depth_snr, calc_snr)

    return {
        "period": period,
        "epoch": t0,
        "duration_hours": dur * 24.0,
        "depth_ppm": depth * 1e6,
        "snr": float(snr),
    }


def build_folded_window(t, det_flux, period, epoch, duration_hours):
    phase = ((t - epoch + 0.5 * period) % period) / period - 0.5
    dur_phase = max(0.01, (duration_hours / 24.0) / period)
    half_win = min(0.5, dur_phase * 4.0)
    mask = np.abs(phase) <= half_win
    if np.sum(mask) < 30:
        mask = np.abs(phase) <= 0.15
    p_sub = phase[mask]
    f_sub = det_flux[mask]
    order = np.argsort(p_sub)
    p_sub = p_sub[order]
    f_sub = f_sub[order]
    bins = np.linspace(-half_win, half_win, 202)
    digitized = np.digitize(p_sub, bins)
    binned = np.array([
        np.median(f_sub[digitized == i]) if np.any(digitized == i) else 0.0
        for i in range(1, 202)
    ], dtype=np.float32)
    return binned


def analyze_star(tic_id, t, f, secs, device, ai_model, snr_thresh=6.8):
    t_start = time.time()
    det = gpu_fast_detrend(f, device=device, window=101)
    t_bls, det_bls = bin_lightcurve_fast(t, det, max_points=25000)

    baseline = float(t_bls[-1] - t_bls[0])
    n_secs = len(secs.split("+")) if "+" in secs else 1

    ff_s1, max_f_s1 = compute_adaptive_bls_grid(baseline, n_secs, stage=1)
    stage1_max = min(65.0, baseline * 0.48)
    durations_s1 = [1.0, 2.0, 3.5, 5.0, 7.5, 10.0]
    best_s1 = run_bls_stage(
        t_bls,
        det_bls,
        min_p=0.5,
        max_p=stage1_max,
        durations_hours=durations_s1,
        frequency_factor=ff_s1,
        max_freqs=max_f_s1,
    )

    best_s2 = None
    ran_s2 = False
    if n_secs >= 2 and baseline > 45.0:
        ran_s2 = True
        ff_s2, max_f_s2 = compute_adaptive_bls_grid(baseline, n_secs, stage=2)
        stage2_max = min(365.0, baseline * 0.48)
        durations_s2 = [3.5, 6.0, 9.5, 14.0, 22.0]
        best_s2 = run_bls_stage(
            t_bls,
            det_bls,
            min_p=20.0,
            max_p=stage2_max,
            durations_hours=durations_s2,
            frequency_factor=ff_s2,
            max_freqs=max_f_s2,
        )

    candidates = [c for c in (best_s1, best_s2) if c is not None]
    dt = time.time() - t_start

    if not candidates:
        return None, dt, ran_s2

    best = max(candidates, key=lambda x: x["snr"])
    if best["snr"] < snr_thresh:
        return None, dt, ran_s2

    window_201 = build_folded_window(t, det, best["period"], best["epoch"], best["duration_hours"])
    ai_prob = ai_predict_transit(ai_model, device, window_201)
    best["ai_prob"] = ai_prob
    best["tic_id"] = str(tic_id)
    best["sector"] = secs
    return best, dt, ran_s2


def save_candidate_row(cand, is_first_in_session=False):
    row = {
        "tic_id": str(cand["tic_id"]),
        "sector": cand["sector"],
        "period": round(cand["period"], 6),
        "epoch": round(cand["epoch"], 6),
        "duration_hours": round(cand["duration_hours"], 3),
        "depth_ppm": round(cand["depth_ppm"], 1),
        "snr": round(cand["snr"], 2),
        "ai_prob": round(cand["ai_prob"], 4),
        "catalog_status": "",
    }
    df_new = pd.DataFrame([row])

    # 1. Сохраняем в общую накопительную базу
    if os.path.exists(CANDIDATES_CSV):
        try:
            df_old = pd.read_csv(CANDIDATES_CSV, dtype={"tic_id": str})
            df_out = pd.concat([df_old, df_new], ignore_index=True)
            df_out.drop_duplicates(subset=["tic_id", "period"], keep="last", inplace=True)
        except Exception:
            df_out = df_new
    else:
        df_out = df_new
    df_out.to_csv(CANDIDATES_CSV, index=False)

    # 2. Сохраняем в очередь ТОЛЬКО новых кандидатов текущего сеанса (--only-new)
    if is_first_in_session or not os.path.exists(SESSION_NEW_CSV):
        df_new.to_csv(SESSION_NEW_CSV, index=False)
    else:
        try:
            df_s_old = pd.read_csv(SESSION_NEW_CSV, dtype={"tic_id": str})
            df_s_out = pd.concat([df_s_old, df_new], ignore_index=True)
            df_s_out.drop_duplicates(subset=["tic_id", "period"], keep="last", inplace=True)
            df_s_out.to_csv(SESSION_NEW_CSV, index=False)
        except Exception:
            df_new.to_csv(SESSION_NEW_CSV, index=False)


def main():
    parser = argparse.ArgumentParser(description="EXOAI HUNTER v4.0 Каскадный сканер TESS (TransitNet v4)")
    parser.add_argument("--sector", type=int, default=85, help="Номер сектора TESS")
    parser.add_argument("--limit", type=int, default=50, help="Сколько новых звёзд проверить")
    parser.add_argument("--workers", type=int, default=4, help="Число потоков загрузки")
    parser.add_argument("--snr", type=float, default=6.8, help="Порог SNR")
    parser.add_argument("--max-rstar", type=float, default=3.5, help="Отсев гигантов крупнее R_sun")
    parser.add_argument("--tic", type=str, default="", help="Точечная проверка одного TIC")
    args = parser.parse_args()

    # Сбрасываем список новых кандидатов текущего сеанса при старте нового поиска
    pd.DataFrame(columns=[
        "tic_id", "sector", "period", "epoch", "duration_hours",
        "depth_ppm", "snr", "ai_prob", "catalog_status"
    ]).to_csv(SESSION_NEW_CSV, index=False)

    ai_model, device, model_info = load_ai_model()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    safe_print(
        f"[Engine] Ускорение: GPU CUDA ({gpu_name}) | Потоков MAST: {args.workers} | VizieR: max 4 | "
        f"Адаптивный BLS | Фильтр гигантов: R* <= {args.max_rstar} Rsun | "
        f"Нейросеть: TransitNet ({model_info}) | SNR >= {args.snr}"
    )

    if args.tic:
        tid = re.sub(r"[^0-9]", "", args.tic)
        safe_print(f"[SingleTarget] Прямая загрузка TIC {tid}...")
        t, f, secs, from_cache = download_and_stitch_tic(tid)
        if t is None:
            safe_print(f"[Skip] TIC {tid}: нет данных TESS.")
            return
        cand, dt, ran_s2 = analyze_star(tid, t, f, secs, device, ai_model, snr_thresh=args.snr)
        mode_tag = "S1+S2(Adaptive)" if ran_s2 else "S1"
        src_tag = "NPZ-кэш" if from_cache else "MAST-API"
        if cand:
            save_candidate_row(cand, is_first_in_session=True)
            safe_print(
                f"[КАНДИДАТ!] TIC {tid} ({secs}, {src_tag}) [{mode_tag}, {dt:.1f}с] -> "
                f"P={cand['period']:.4f}д, Depth={cand['depth_ppm']:.0f}ppm, SNR={cand['snr']:.1f}, AI={cand['ai_prob']*100:.1f}%"
            )
        else:
            safe_print(f"[Clean] TIC {tid} ({secs}, {src_tag}) [{mode_tag}, {dt:.1f}с] -> транзитов выше порога не найдено.")
        return

    safe_print(f"[SectorSearch] Получение списка SPOC для Сектора {args.sector}...")
    all_tics = fetch_sector_tics(args.sector)
    scanned = load_scanned_tics()
    raw_pending = [tid for tid in all_tics if tid not in scanned][: args.limit]

    if not raw_pending:
        safe_print("[Done] Все звёзды из списка уже проверены.")
        return

    safe_print(f"[GiantFilter] Пакетная проверка радиусов {len(raw_pending)} звёзд по каталогу TIC 8.2 (макс. 4 потока VizieR)...")
    pending, skipped_giants = batch_filter_giants(raw_pending, max_r_star=args.max_rstar)
    for g_tid, g_rad in skipped_giants:
        mark_scanned(g_tid)

    safe_print(
        f"[SectorSearch] Сектор {args.sector}: взято {len(raw_pending)} | Отсеяно гигантов (>{args.max_rstar} Rsun): {len(skipped_giants)} | "
        f"В работу на GPU: {len(pending)} ({args.workers} потока прямой закачки)"
    )

    if not pending:
        safe_print("[Done] Вся партия состояла из звёзд-гигантов и пропущена.")
        return

    hits = 0
    done_count = 0
    total = len(pending)
    prefetch_window = max(args.workers * 2, 6)
    pending_iter = iter(pending)
    in_flight = {}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in range(min(prefetch_window, total)):
            tid = next(pending_iter)
            in_flight[pool.submit(download_and_stitch_tic, tid)] = tid

        while in_flight:
            done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                tid = in_flight.pop(fut)
                try:
                    nxt = next(pending_iter)
                    in_flight[pool.submit(download_and_stitch_tic, nxt)] = nxt
                except StopIteration:
                    pass

                done_count += 1
                try:
                    t, f, secs, from_cache = fut.result()
                    if t is None:
                        safe_print(f"[{done_count}/{total}] TIC {tid}: данных нет или таймаут MAST, пропуск.")
                        mark_scanned(tid)
                        safe_print(f"[PROGRESS] {done_count}/{total} | hits={hits}")
                        continue

                    src_tag = "КЭШ" if from_cache else "MAST-API"
                    cand, dt, ran_s2 = analyze_star(tid, t, f, secs, device, ai_model, snr_thresh=args.snr)
                    mark_scanned(tid)
                    mode_tag = "S1+S2(365д)" if ran_s2 else "S1(65д)"

                    if cand:
                        hits += 1
                        save_candidate_row(cand, is_first_in_session=(hits == 1))
                        safe_print(
                            f"[{done_count}/{total}] [КАНДИДАТ!] TIC {tid} ({secs}, {src_tag}) [{mode_tag}, {dt:.1f}с] | "
                            f"P={cand['period']:.4f} дн. | Depth={cand['depth_ppm']:.0f} ppm | SNR={cand['snr']:.1f} | AI={cand['ai_prob']*100:.1f}%"
                        )
                    else:
                        safe_print(f"[{done_count}/{total}] --- [Чисто] TIC {tid} ({secs}, {src_tag}, {len(t)} тчк) [{mode_tag}, {dt:.1f}с]")
                except Exception as e:
                    safe_print(f"[{done_count}/{total}] TIC {tid}: ошибка ({e})")

                safe_print(f"[PROGRESS] {done_count}/{total} | hits={hits}")

    safe_print(f"[Finish] Партия завершена. Проверено: {total} | Отсеяно гигантов: {len(skipped_giants)} | Найдено кандидатов: {hits}")


if __name__ == "__main__":
    main()
