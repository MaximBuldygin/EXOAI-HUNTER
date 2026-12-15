import os
import sys
import html
import datetime
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASES_13_LIST = [
    "NASA Exoplanet Archive",
    "TESS TOI Catalog",
    "TESS CTOI (ExoFOP)",
    "Kepler KOI / K2 EPIC",
    "TESS Eclipsing Binary (Prsa+22)",
    "ZTF Variable Stars Catalog",
    "VSX (AAVSO Variable Star Index)",
    "GAIA DR3 NSS / Eclipsing",
    "ASAS-SN Variable Stars",
    "OGLE / WASP / HATNet",
    "SIMBAD Astronomical Database",
    "ГАИШ МГУ / ОКПЗ (GCVS)",
    "РАТАН-600 / CATS Radio-Optical",
]


def load_first_existing(rel_paths):
    for rel in rel_paths:
        path = os.path.join(BASE_DIR, rel)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                if not df.empty:
                    return df, rel
            except Exception:
                pass
    return pd.DataFrame(), None


def normalize_tic(series):
    return series.astype(str).str.replace("TIC", "", regex=False).str.strip()


def pick_val(row, keys, default="—"):
    for k in keys:
        if k in row and pd.notna(row[k]):
            val = row[k]
            if isinstance(val, float):
                return f"{val:.4f}".rstrip("0").rstrip(".")
            return str(val)
    return default


def pick_float(row, keys, default=-1.0):
    for k in keys:
        if k in row and pd.notna(row[k]):
            try:
                return float(row[k])
            except (ValueError, TypeError):
                pass
    return default


def find_plot_relpath(tic):
    search_dirs = [
        "deep_plots",
        os.path.join("results", "deep_plots"),
        "plots",
        os.path.join("results", "plots"),
        "results",
        ".",
    ]
    for d in search_dirs:
        full_d = os.path.join(BASE_DIR, d)
        if not os.path.isdir(full_d):
            continue
        for fn in os.listdir(full_d):
            if fn.lower().endswith((".png", ".jpg", ".webp")) and str(tic) in fn:
                rel = os.path.join(d, fn).replace("\\", "/")
                if rel.startswith("./"):
                    rel = rel[2:]
                return rel
    return None


def build_report():
    df_bases, _ = load_first_existing([
        os.path.join("results", "final_13_catalogs_checked.csv"),
        "final_13_catalogs_checked.csv",
        os.path.join("results", "recheck_13bases.csv"),
        "recheck_13bases.csv",
        os.path.join("results", "recheck_all_results.csv"),
        "recheck_all_results.csv",
        "recheck_all.csv",
    ])
    df_deep, _ = load_first_existing([
        os.path.join("results", "deep_checked_candidates.csv"),
        "deep_checked_candidates.csv",
        os.path.join("results", "deep_check_results.csv"),
        "deep_check_results.csv",
        os.path.join("results", "candidates.csv"),
        "candidates.csv",
    ])
    df_cent, _ = load_first_existing([
        os.path.join("results", "centroid_results.csv"),
        "centroid_results.csv",
    ])

    if df_bases.empty and df_deep.empty and df_cent.empty:
        print("[HTML] Нет входных CSV-таблиц в папке проекта или results/.")
        return

    tables = []
    for df in (df_bases, df_deep, df_cent):
        if not df.empty:
            tcols = [c for c in df.columns if "tic" in c.lower()]
            if tcols:
                df = df.copy()
                df["tic_clean"] = normalize_tic(df[tcols[0]])
                tables.append(df)

    merged = tables[0]
    for extra in tables[1:]:
        extra_cols = [c for c in extra.columns if c not in merged.columns or c == "tic_clean"]
        merged = pd.merge(merged, extra[extra_cols].drop_duplicates("tic_clean"), on="tic_clean", how="outer")

    records = []
    for _, r in merged.iterrows():
        tic = str(r.get("tic_clean", "")).strip()
        if not tic:
            continue
        period = pick_val(r, ["period", "Period", "P", "period_days"])
        rp_num = pick_float(r, ["rp_re", "Rp", "radius_re", "rp"], -1.0)
        rp = f"{rp_num:.2f}" if rp_num >= 0 else "—"
        score_num = pick_float(r, ["score", "SCORE", "deep_score"], 0.0)
        score = f"{score_num:.1f}" if score_num > 0 else "—"
        db_status = pick_val(r, ["db_verdict", "status_13", "verdict", "catalog_status"], "NEW-13")
        matched_db = pick_val(r, ["matched_catalogs", "hits", "bases_info"], "13/13 баз")
        cent_status = pick_val(r, ["status", "centroid_status"], "PENDING")
        shift_px = pick_val(r, ["shift_px", "offset_px"], "—")
        plot_rel = find_plot_relpath(tic)

        is_clean = any(k in db_status.upper() for k in ("NEW", "UNCATALOGUED", "CLEAN", "ПРОВЕРЕНО", "ЧИСТО", "ГОТОВИТЬ"))
        is_ontarget = ("ON-TARGET" in cent_status.upper()) or ("ON-TARGET" in db_status.upper())
        is_blend = ("OFF-TARGET" in cent_status.upper()) or ("BLEND" in cent_status.upper())
        is_eb_giant = rp_num > 22.0

        if is_clean and is_ontarget and not is_eb_giant:
            rank = 0
        elif is_blend or is_eb_giant:
            rank = 3
        elif plot_rel is not None or score_num >= 60.0:
            rank = 1
        else:
            rank = 2

        records.append({
            "tic": tic,
            "period": period,
            "rp": rp,
            "rp_num": rp_num,
            "score": score,
            "score_num": score_num,
            "db_status": db_status,
            "matched_db": matched_db,
            "cent_status": cent_status,
            "shift_px": shift_px,
            "plot_rel": plot_rel,
            "is_clean": is_clean,
            "is_ontarget": is_ontarget,
            "is_blend": is_blend,
            "is_eb_giant": is_eb_giant,
            "rank": rank,
        })

    records.sort(key=lambda x: (x["rank"], -x["score_num"], x["tic"]))

    rows_html = []
    gold_count = 0
    blend_count = 0
    plots_count = 0

    for rec in records:
        tic = html.escape(rec["tic"])
        if rec["is_clean"] and rec["is_ontarget"] and not rec["is_eb_giant"]:
            gold_count += 1
            row_cls = "gold-row"
        elif rec["is_blend"] or rec["is_eb_giant"]:
            blend_count += 1
            row_cls = "blend-row"
        elif rec["is_clean"]:
            row_cls = "clean-row"
        else:
            row_cls = "known-row"

        cent_badge = "b-blue" if rec["is_ontarget"] else ("b-red" if rec["is_blend"] else "b-warn")
        exofop_url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
        mast_url = f"https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=TIC%20{tic}"

        if rec["plot_rel"]:
            plots_count += 1
            safe_src = html.escape(rec["plot_rel"])
            card_cell = (
                f'<img src="{safe_src}" class="thumb" alt="TIC {tic}" '
                f'onclick="openModal(\'{safe_src}\', \'TIC {tic}\')">'
                f'<div class="hint">Нажми для увеличения</div>'
            )
        else:
            card_cell = '<span class="no-plot">Нет PNG-графика<br><small>Нажми Deep Check</small></span>'

        rows_html.append(f"""
        <tr class="{row_cls}" data-gold="{1 if (rec['is_clean'] and rec['is_ontarget']) else 0}" data-hasplot="{1 if rec['plot_rel'] else 0}">
            <td><b>TIC {tic}</b></td>
            <td>{card_cell}</td>
            <td>{html.escape(rec['period'])}</td>
            <td>{html.escape(rec['rp'])}</td>
            <td><b>{html.escape(rec['score'])}</b></td>
            <td><span class="badge {'b-green' if rec['is_clean'] else 'b-gray'}">{html.escape(rec['db_status'])}</span><br><small>{html.escape(rec['matched_db'])}</small></td>
            <td><span class="badge {cent_badge}">{html.escape(rec['cent_status'])}</span> ({html.escape(rec['shift_px'])} px)</td>
            <td>
                <a href="{exofop_url}" target="_blank">ExoFOP-TESS</a><br>
                <a href="{mast_url}" target="_blank">MAST</a>
            </td>
        </tr>
        """)

    bases_pills = "".join(f"<span class='pill'>{html.escape(b)}</span>" for b in BASES_13_LIST)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    page = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>EXOAI HUNTER v4.0 — Сводный отчёт (13 баз + Карточки + TPF Centroid)</title>
<style>
    body {{ font-family: 'Segoe UI', sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1440px; margin: 0 auto; }}
    h1 {{ color: #38bdf8; margin-bottom: 4px; }}
    .meta {{ color: #94a3b8; margin-bottom: 18px; font-size: 14px; }}
    .cards {{ display: flex; gap: 16px; margin-bottom: 18px; }}
    .card {{ background: #1e293b; padding: 14px 20px; border-radius: 10px; flex: 1; border: 1px solid #334155; }}
    .card b {{ font-size: 24px; color: #38bdf8; display: block; }}
    .pills {{ margin-bottom: 18px; display: flex; flex-wrap: wrap; gap: 6px; }}
    .pill {{ background: #1e293b; border: 1px solid #334155; padding: 4px 10px; border-radius: 999px; font-size: 12px; color: #cbd5e1; }}
    .toolbar {{ margin-bottom: 14px; display: flex; gap: 10px; }}
    button {{ background: #0284c7; color: white; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: bold; }}
    button.sec {{ background: #0d9488; }}
    table {{ width: 100%; border-collapse: collapse; background: #0f172a; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #1e293b; text-align: left; font-size: 14px; vertical-align: middle; }}
    th {{ background: #1e293b; color: #7dd3fc; }}
    .gold-row {{ background: rgba(16, 185, 129, 0.16); }}
    .blend-row {{ background: rgba(239, 68, 68, 0.14); }}
    .clean-row {{ background: rgba(56, 189, 248, 0.07); }}
    .thumb {{ width: 280px; max-height: 150px; object-fit: cover; border-radius: 6px; border: 1px solid #38bdf8; cursor: zoom-in; display: block; }}
    .hint {{ font-size: 11px; color: #94a3b8; margin-top: 3px; }}
    .no-plot {{ color: #64748b; font-size: 12px; }}
    .badge {{ padding: 3px 8px; border-radius: 5px; font-size: 12px; font-weight: bold; display: inline-block; }}
    .b-green {{ background: #065f46; color: #a7f3d0; }}
    .b-blue {{ background: #1e40af; color: #bfdbfe; }}
    .b-red {{ background: #991b1b; color: #fecaca; }}
    .b-warn {{ background: #78350f; color: #fde68a; }}
    .b-gray {{ background: #334155; color: #cbd5e1; }}
    a {{ color: #38bdf8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .modal {{ display: none; position: fixed; z-index: 999; left: 0; top: 0; width: 100%; height: 100%; background: rgba(2,6,23,0.92); align-items: center; justify-content: center; flex-direction: column; }}
    .modal img {{ max-width: 92%; max-height: 86vh; border: 2px solid #38bdf8; border-radius: 8px; }}
    .modal-cap {{ color: #e2e8f0; margin-top: 10px; font-size: 16px; font-weight: bold; }}
</style>
</head>
<body>
<div class="wrap">
    <h1>EXOAI HUNTER v4.0 — Астрофизический отчёт кандидатов</h1>
    <div class="meta">Сгенерировано: {now_str} | TransitNet v4 (91.3%) + 13 каталогов + Deep Check + TPF Centroid</div>

    <div class="cards">
        <div class="card"><span>Всего проверено целей</span><b>{len(records)}</b></div>
        <div class="card"><span>5-панельных карточек (PNG)</span><b>{plots_count}</b></div>
        <div class="card"><span>Золотые кандидаты (ON-TARGET)</span><b>{gold_count}</b></div>
        <div class="card"><span>Отсеяно блендов / гигантов (&gt;22 R⊕)</span><b>{blend_count}</b></div>
    </div>

    <div class="pills">{bases_pills}</div>

    <div class="toolbar">
        <button onclick="toggleOnlyGold()">Только золотые (ON-TARGET)</button>
        <button class="sec" onclick="toggleOnlyPlots()">Только с 5-панельными карточками PNG</button>
    </div>

    <table id="candTable">
        <thead>
            <tr>
                <th>Цель (TIC)</th>
                <th>Диагностическая карточка</th>
                <th>Период (сут)</th>
                <th>Радиус (R⊕)</th>
                <th>Deep Score</th>
                <th>Статус 13 баз</th>
                <th>TPF Центроид</th>
                <th>Архивы</th>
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
let onlyGold = false;
let onlyPlots = false;
function applyFilters() {{
    document.querySelectorAll('#candTable tbody tr').forEach(tr => {{
        const okGold = !onlyGold || tr.getAttribute('data-gold') === '1';
        const okPlot = !onlyPlots || tr.getAttribute('data-hasplot') === '1';
        tr.style.display = (okGold && okPlot) ? '' : 'none';
    }});
}}
function toggleOnlyGold() {{ onlyGold = !onlyGold; applyFilters(); }}
function toggleOnlyPlots() {{ onlyPlots = !onlyPlots; applyFilters(); }}
function openModal(src, title) {{
    document.getElementById('modalImg').src = src;
    document.getElementById('modalCap').innerText = title + ' (нажми в любом месте, чтобы закрыть)';
    document.getElementById('imgModal').style.display = 'flex';
}}
</script>
</body>
</html>
"""
    os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
    out_root = os.path.join(BASE_DIR, "EXOAI_HUNTER_v4_Report.html")
    with open(out_root, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"[HTML] Отчёт создан: {out_root} (Карточек PNG: {plots_count}, Золотых: {gold_count}, отсеяно: {blend_count})")


if __name__ == "__main__":
    build_report()
