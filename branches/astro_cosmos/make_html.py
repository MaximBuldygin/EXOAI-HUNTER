import os
import re
import glob
import json
import sqlite3
import subprocess
from datetime import datetime, timezone
import pandas as pd

RESULTS_DIR = os.environ.get("EXOAI_RESULTS_DIR", r"K:\OPERATSIYA_U_PLATFORM\results")
if not os.path.isdir(RESULTS_DIR):
    RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

WAL_PATH = os.path.join(RESULTS_DIR, "exoai_eternal_wal_cache.sqlite")
REPORT_PATH = os.path.join(RESULTS_DIR, "EXOAI_HUNTER_v5_Report.html")


def _clean_tic(val):
    if val is None:
        return ""
    return re.sub(r"[^0-9]", "", str(val))


def _safe_float(val, default=None):
    try:
        if val is None or str(val).strip() in ("", "nan", "None", "NULL", "—"):
            return default
        return float(val)
    except Exception:
        return default


def _first_valid(row, keys, default=None):
    for k in keys:
        if k in row and row[k] is not None:
            v = str(row[k]).strip()
            if v not in ("", "nan", "None", "NULL", "—"):
                return row[k]
    return default


def _find_plot(tic, folders, patterns):
    for folder in folders:
        dpath = os.path.join(RESULTS_DIR, folder)
        if not os.path.isdir(dpath):
            continue
        for pat in patterns:
            matches = glob.glob(os.path.join(dpath, pat.format(tic=tic)))
            if matches:
                return os.path.relpath(matches[0], RESULTS_DIR).replace("\\", "/")
    return ""


def load_all_candidates():
    records = {}

    csv_sources = [
        ("verified_registry.csv", 1),
        ("rechecked_candidates.csv", 2),
        ("deep_check_summary.csv", 3),
        ("deep_checked_candidates.csv", 3),
        ("centroid_results.csv", 4),
        ("centroid_check_summary.csv", 4),
        ("gold_mcmc_results.csv", 5),
        ("ctoi_16rows_registry.csv", 6),
    ]

    for fname, prio in csv_sources:
        fpath = os.path.join(RESULTS_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            df = pd.read_csv(fpath, dtype=str, on_bad_lines="skip")
            df.columns = [str(c).strip() for c in df.columns]
            tic_col = next((c for c in df.columns if c.lower() in ("tic", "tic_id", "id", "target")), None)
            if not tic_col:
                continue
            for _, r in df.iterrows():
                row = r.to_dict()
                tic = _clean_tic(row.get(tic_col))
                if not tic:
                    continue
                rec = records.setdefault(tic, {"tic": tic})
                for k, v in row.items():
                    if v is not None and str(v).strip() not in ("", "nan", "None", "NULL"):
                        if prio >= rec.get(f"_prio_{k}", 0):
                            rec[k] = str(v).strip()
                            rec[f"_prio_{k}"] = prio
        except Exception:
            pass

    wal_count = 0
    if os.path.isfile(WAL_PATH):
        try:
            con = sqlite3.connect(WAL_PATH)
            cur = con.cursor()
            try:
                cur.execute("SELECT COUNT(*) FROM eternal_cache")
                wal_count = cur.fetchone()[0] or 0
            except Exception:
                pass
            try:
                cur.execute("SELECT * FROM pipeline_master_state")
                cols = [d[0] for d in cur.description]
                for tup in cur.fetchall():
                    row = dict(zip(cols, tup))
                    tic = _clean_tic(row.get("tic_id"))
                    if not tic:
                        continue
                    rec = records.setdefault(tic, {"tic": tic})
                    for k, v in row.items():
                        if v is not None and str(v).strip() not in ("", "nan", "None", "NULL"):
                            rec[k] = str(v).strip()
            except Exception:
                pass
            con.close()
        except Exception:
            pass

    mcmc_dir = os.path.join(RESULTS_DIR, "gold_mcmc")
    mcmc_json_count = 0
    if os.path.isdir(mcmc_dir):
        for jpath in glob.glob(os.path.join(mcmc_dir, "*.json")):
            mcmc_json_count += 1
            try:
                with open(jpath, "r", encoding="utf-8") as f:
                    jd = json.load(f)
                tic = _clean_tic(jd.get("tic") or jd.get("tic_id") or os.path.basename(jpath))
                if tic:
                    rec = records.setdefault(tic, {"tic": tic})
                    rec["gold_mcmc_done"] = "1"
                    params = jd.get("params", {})
                    if isinstance(params, dict):
                        for pk, pv in params.items():
                            if isinstance(pv, dict) and "median" in pv:
                                rec[pk] = str(pv["median"])
                            elif pv is not None:
                                rec[pk] = str(pv)
            except Exception:
                pass

    items = []
    for tic, rec in records.items():
        period = _safe_float(_first_valid(rec, ["period_d", "period", "P_days", "bls_period"]))
        epoch = _safe_float(_first_valid(rec, ["t0_bjd", "epoch", "t0", "bls_epoch"]))
        dur_h = _safe_float(_first_valid(rec, ["duration_hr", "duration_h", "dur_hr", "T14_hr"]))
        rp = _safe_float(_first_valid(rec, ["rp_rearth", "rp_re", "radius_re", "r_planet", "Rp_Re"]))
        teq = _safe_float(_first_valid(rec, ["teq_k", "Teq_K", "temp_eq", "Teq"]))
        depth = _safe_float(_first_valid(rec, ["depth_ppm", "depth", "transit_depth_ppm"]))
        snr = _safe_float(_first_valid(rec, ["snr", "SNR", "sde", "SDE", "mes"]))
        score = _safe_float(_first_valid(rec, ["score", "Score", "final_score", "vetting_score"]), 0.0)
        fpp = _safe_float(_first_valid(rec, ["fpp_val", "fpp", "FPP"]))
        nfpp = _safe_float(_first_valid(rec, ["nfpp_val", "nfpp", "NFPP"]))
        centroid_st = str(_first_valid(rec, ["centroid_status", "status_l4", "tpf_verdict", "centroid"], "—"))
        verdict = str(_first_valid(rec, ["verdict", "status_l3", "status_l1", "status"], "CANDIDATE"))
        gold_locked = str(rec.get("gold_locked", "0")) in ("1", "True", "true", "GOLD")

        img_deep = _find_plot(tic, ["deep_check_plots", "deep_plots"], [f"*{tic}*deep*.png", f"*{tic}*.png"])
        img_cent = _find_plot(tic, ["centroid_plots"], [f"*{tic}*centroid*.png", f"*{tic}*tpf*.png", f"*{tic}*.png"])
        img_mcmc = _find_plot(tic, ["mcmc_plots", "gold_mcmc"], [f"*{tic}*corner*.png", f"*{tic}*mcmc*.png", f"*{tic}*fit*.png"])

        has_mcmc = bool(img_mcmc) or str(rec.get("gold_mcmc_done", "0")) == "1"
        has_deep = bool(img_deep)
        has_cent = bool(img_cent) or ("ON-TARGET" in centroid_st.upper())

        rank_key = (
            1 if has_mcmc else 0,
            1 if (has_deep and has_cent) else 0,
            1 if (has_deep or has_cent) else 0,
            1 if (rp is not None and period is not None) else 0,
            score or 0.0,
        )

        items.append({
            "tic": tic,
            "period": period,
            "epoch": epoch,
            "dur_h": dur_h,
            "rp": rp,
            "teq": teq,
            "depth": depth,
            "snr": snr,
            "score": score or 0.0,
            "fpp": fpp,
            "nfpp": nfpp,
            "centroid_st": centroid_st,
            "verdict": verdict,
            "gold_locked": gold_locked,
            "has_mcmc": has_mcmc,
            "img_deep": img_deep,
            "img_cent": img_cent,
            "img_mcmc": img_mcmc,
            "rank_key": rank_key,
        })

    items.sort(key=lambda x: x["rank_key"], reverse=True)
    mcmc_total = max(mcmc_json_count, sum(1 for x in items if x["has_mcmc"]))
    return items, wal_count, mcmc_total


def build_html():
    items, wal_count, mcmc_total = load_all_candidates()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    cards_html = []
    for idx, it in enumerate(items, 1):
        tic = it["tic"]
        p_str = f"{it['period']:.6f} д" if it["period"] is not None else "—"
        rp_str = f"{it['rp']:.2f} R⊕" if it["rp"] is not None else "—"
        teq_str = f"{it['teq']:.1f} K" if it["teq"] is not None else "—"
        d_part = f"{it['depth']:.0f} ppm" if it["depth"] is not None else "—"
        s_part = f"{it['snr']:.1f}" if it["snr"] is not None else "—"
        ds_str = f"{d_part} / {s_part}"
        fpp_str = f"{it['fpp']:.4f}" if it["fpp"] is not None else "—"
        nfpp_str = f"{it['nfpp']:.4f}" if it["nfpp"] is not None else "—"
        cent_up = it["centroid_st"].upper()
        cent_cls = "ok" if "ON-TARGET" in cent_up else ("bad" if "OFF" in cent_up else "")

        badges = [f'<span class="badge">{it["verdict"]}</span>']
        if it["has_mcmc"]:
            badges.append('<span class="badge gold">★ GOLD MCMC</span>')
        if it["gold_locked"]:
            badges.append('<span class="badge lock">🔒 GOLD LOCKED</span>')
        if "ON-TARGET" in cent_up:
            badges.append('<span class="badge ok">◎ ON-TARGET</span>')

        plots = []
        if it["img_deep"]:
            plots.append(
                f'<a class="plot-box" href="{it["img_deep"]}" target="_blank">'
                f'<img src="{it["img_deep"]}" loading="lazy" alt="Deep Check {tic}">'
                f'<span>Deep Check (L3)</span></a>'
            )
        if it["img_cent"]:
            plots.append(
                f'<a class="plot-box" href="{it["img_cent"]}" target="_blank">'
                f'<img src="{it["img_cent"]}" loading="lazy" alt="Centroid TPF {tic}">'
                f'<span>Centroid TPF (L4)</span></a>'
            )
        if it["img_mcmc"]:
            plots.append(
                f'<a class="plot-box" href="{it["img_mcmc"]}" target="_blank">'
                f'<img src="{it["img_mcmc"]}" loading="lazy" alt="Gold MCMC {tic}">'
                f'<span>Gold MCMC Corner (L5)</span></a>'
            )
        plots_row = f'<div class="plots-grid">{"".join(plots)}</div>' if plots else ""

        ep_txt = f"{it['epoch']:.5f}" if it["epoch"] is not None else "TBD"
        dur_txt = f"{it['dur_h']:.2f}" if it["dur_h"] is not None else "TBD"
        dep_txt = f"{it['depth']:.1f}" if it["depth"] is not None else "TBD"
        rp_txt = f"{it['rp']:.2f}" if it["rp"] is not None else "TBD"

        ctoi_text = (
            f"Target: TIC {tic} | Observer ID: 28989 (buldygin) | Software: EXOAI HUNTER v5.0\n"
            f"Period (days): {p_str} | Transit Midpoint (BJD): {ep_txt} | Duration (hrs): {dur_txt}\n"
            f"Depth (ppm): {dep_txt} | Est. Planet Radius (R_Earth): {rp_txt} | Centroid: {it['centroid_st']}\n"
            f"TRICERATOPS+ FPP: {fpp_str} | NFPP: {nfpp_str} | ExoFOP: https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
        )

        search_blob = f"{tic} {it['verdict']} {it['centroid_st']} {'GOLD' if it['has_mcmc'] else ''}".lower()
        cards_html.append(f"""
        <div class="card" data-search="{search_blob}">
          <div class="card-head">
            <div class="card-title">
              <span class="idx">#{idx}</span>
              <a class="tic-link" href="https://exofop.ipac.caltech.edu/tess/target.php?id={tic}" target="_blank">TIC {tic}</a>
              {"".join(badges)}
            </div>
            <div class="score-pill">Score: <b>{it['score']:.1f}</b></div>
          </div>
          <div class="metrics">
            <div class="m"><span>Период</span><b>{p_str}</b></div>
            <div class="m"><span>Радиус Rp</span><b>{rp_str}</b></div>
            <div class="m"><span>Темп. Teq</span><b>{teq_str}</b></div>
            <div class="m"><span>Глубина / SNR</span><b>{ds_str}</b></div>
            <div class="m"><span>Центроид L4</span><b class="{cent_cls}">{it['centroid_st']}</b></div>
            <div class="m"><span>TRICERATOPS+ FPP</span><b>{fpp_str}</b></div>
            <div class="m"><span>TRICERATOPS+ NFPP</span><b>{nfpp_str}</b></div>
          </div>
          {plots_row}
          <details class="ctoi-box">
            <summary>▸ Паспорт заявки NASA ExoFOP-TESS CTOI (Observer ID 28989 / buldygin)</summary>
            <pre>{ctoi_text}</pre>
          </details>
        </div>
        """)

    page_html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EXOAI HUNTER v5.0 («ОПЕРАЦИЯ Ы») — Сводный Атлас ЦУП</title>
<style>
  :root {{
    --bg: #070b14; --panel: #0d1424; --border: #1e2d4a;
    --text: #e2e8f0; --muted: #8fa3bf; --accent: #38bdf8;
    --gold: #fbbf24; --ok: #34d399; --bad: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); }}
  header {{
    position: sticky; top: 0; z-index: 20; background: rgba(7,11,20,0.95);
    border-bottom: 1px solid var(--border); padding: 14px 24px;
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
  }}
  .brand {{ font-size: 16px; font-weight: 700; color: var(--accent); letter-spacing: 0.4px; }}
  .stats {{ font-size: 12px; color: var(--muted); display: flex; gap: 16px; flex-wrap: wrap; }}
  .stats b {{ color: var(--text); }}
  .toolbar {{ max-width: 1320px; margin: 16px auto 0; padding: 0 20px; display: flex; gap: 10px; flex-wrap: wrap; justify-content: space-between; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .tab {{
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px;
  }}
  .tab.active {{ border-color: var(--accent); color: var(--accent); background: rgba(56,189,248,0.12); }}
  input[type="search"] {{
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 8px 14px; border-radius: 8px; min-width: 280px; font-size: 13px;
  }}
  main {{ max-width: 1320px; margin: 16px auto 40px; padding: 0 20px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 14px;
  }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }}
  .card-title {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .idx {{ color: var(--muted); font-size: 13px; }}
  .tic-link {{ color: var(--accent); font-weight: 700; font-size: 16px; text-decoration: none; }}
  .tic-link:hover {{ text-decoration: underline; }}
  .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 6px; background: #162238; color: var(--muted); border: 1px solid var(--border); }}
  .badge.gold {{ color: var(--gold); border-color: rgba(251,191,36,0.45); background: rgba(251,191,36,0.1); }}
  .badge.lock {{ color: var(--ok); border-color: rgba(52,211,153,0.45); background: rgba(52,211,153,0.1); }}
  .badge.ok {{ color: var(--ok); border-color: rgba(52,211,153,0.4); }}
  .score-pill {{ font-size: 13px; color: var(--accent); background: rgba(56,189,248,0.1); padding: 4px 10px; border-radius: 8px; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .m {{ background: rgba(7,11,20,0.55); border: 1px solid rgba(30,45,74,0.7); border-radius: 8px; padding: 8px 10px; }}
  .m span {{ display: block; font-size: 11px; color: var(--muted); margin-bottom: 3px; }}
  .m b {{ font-size: 14px; }}
  .m b.ok {{ color: var(--ok); }}
  .m b.bad {{ color: var(--bad); }}
  .plots-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 12px; }}
  .plot-box {{
    display: block; text-decoration: none; color: var(--muted); font-size: 12px;
    background: #050811; border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
  }}
  .plot-box img {{ width: 100%; height: 175px; object-fit: cover; display: block; }}
  .plot-box span {{ display: block; padding: 6px 10px; }}
  .ctoi-box {{ margin-top: 10px; font-size: 12px; color: var(--accent); cursor: pointer; }}
  .ctoi-box pre {{
    background: #050811; color: var(--text); padding: 10px 12px; border-radius: 8px;
    border: 1px solid var(--border); overflow-x: auto; font-size: 12px; margin-top: 8px;
  }}
</style>
</head>
<body>
<header>
  <div class="brand">✦ EXOAI HUNTER v5.0 («ОПЕРАЦИЯ Ы») — СВОДНЫЙ АТЛАС ЦУП</div>
  <div class="stats">
    <span>Всего в базе: <b>{len(items)}</b></span>
    <span>Gold MCMC: <b>{mcmc_total}</b></span>
    <span>WAL кэш: <b>{wal_count}</b></span>
    <span>Обновлено: <b>{now_str}</b></span>
  </div>
</header>
<div class="toolbar">
  <div class="tabs">
    <button class="tab active" onclick="filterMode('all', this)">1. Все кандидаты ({len(items)})</button>
    <button class="tab" onclick="filterMode('gold', this)">2. GOLD &amp; MCMC ({mcmc_total})</button>
    <button class="tab" onclick="filterMode('ontarget', this)">3. ON-TARGET Центроид</button>
  </div>
  <input type="search" id="q" placeholder="Фильтр по TIC, статусу, ON-TARGET..." oninput="applyFilter()">
</div>
<main id="list">
  {"".join(cards_html)}
</main>
<script>
let mode = 'all';
function filterMode(m, btn) {{
  mode = m;
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilter();
}}
function applyFilter() {{
  const q = document.getElementById('q').value.trim().toLowerCase();
  document.querySelectorAll('.card').forEach(c => {{
    const s = c.getAttribute('data-search') || '';
    const okMode = (mode === 'all') || (mode === 'gold' && s.includes('gold')) || (mode === 'ontarget' && s.includes('on-target'));
    const okQ = !q || s.includes(q);
    c.style.display = (okMode && okQ) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    return page_html, len(items), mcmc_total, wal_count


def main():
    page_html, total_items, mcmc_total, wal_count = build_html()
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(page_html)

    print(f"[HTML] Сводный отчёт обновлён: {REPORT_PATH} (Кандидатов: {total_items}, Gold MCMC: {mcmc_total}, WAL: {wal_count})")

    if os.name == "nt" and os.path.isfile(REPORT_PATH):
        try:
            subprocess.Popen(["explorer.exe", "/select,", os.path.normpath(REPORT_PATH)])
            print(f"[EXPLORER] Открыта папка с файлом: {REPORT_PATH}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
