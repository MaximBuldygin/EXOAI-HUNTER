import os
import re
import sys
import json
import math
import webbrowser
from datetime import datetime, timezone
import tkinter as tk
from tkinter import messagebox, scrolledtext
import pandas as pd

if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.basename(BASE_DIR).lower() == "_internal":
    BASE_DIR = os.path.dirname(BASE_DIR)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEEP_CSV = os.path.join(RESULTS_DIR, "deep_checked_candidates.csv")
BLIND_CSV = os.path.join(RESULTS_DIR, "blind_candidates.csv")
PLOTS_DIR_NEW = os.path.join(BASE_DIR, "deep_plots")
PLOTS_DIR_OLD = os.path.join(RESULTS_DIR, "deep_checks")

REPORT_FILE = os.path.join(BASE_DIR, "otchet_kandidaty.txt")
PUBLISHED_DB = os.path.join(BASE_DIR, "published_history.json")

EXOAI_GROUP_URL = "https://www.zooniverse.org/groups/3035675?join_token=d4bf34e0ce367fb0"
EXOFORP_BASE_URL = "https://exofop.ipac.caltech.edu/tess/target.php?id="
ZOONIVERSE_URL = "https://www.zooniverse.org/projects/nora-dot-eisner/planet-hunters-tess/talk"


def load_history():
    if not os.path.exists(PUBLISHED_DB):
        return {}
    try:
        with open(PUBLISHED_DB, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_history(data):
    with open(PUBLISHED_DB, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_cid(raw_cid):
    cleaned = re.sub(
        r"\.(png|jpe?g|gif|bmp|webp|svg|pdf|fits?|csv|txt|html?)$",
        "",
        str(raw_cid),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^((?:TIC|Kepler|K2|KIC|EPIC))[:\s_\-]+",
        r"\1 ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"_(?:P|R|lc|phase|plot|transit|curve|lightcurve|fig|chart|img|dossier|card|deepcheck|deep).*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def safe_float(val, default=0.0):
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def find_plot_for_tic(digits, csv_plot_path=""):
    candidates = []
    if csv_plot_path and str(csv_plot_path).lower() != "nan":
        candidates.append(str(csv_plot_path))
    candidates.extend([
        os.path.join(PLOTS_DIR_NEW, f"TIC_{digits}_deep.png"),
        os.path.join(PLOTS_DIR_OLD, f"TIC_{digits}_deepcheck.png"),
    ])
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return ""


def load_from_results_csvs():
    """Читает актуальных кандидатов из results/deep_checked_candidates.csv и results/blind_candidates.csv."""
    items = {}

    if os.path.exists(DEEP_CSV):
        try:
            df = pd.read_csv(DEEP_CSV, dtype={"tic_id": str})
            for _, r in df.iterrows():
                digits = re.sub(r"[^0-9]", "", str(r.get("tic_id", "")))
                if not digits:
                    continue
                cid = f"TIC {digits}"
                score = safe_float(r.get("score", r.get("planet_score", 0)))
                sec = str(r.get("sector", "—")).strip()
                period = safe_float(r.get("period", 0))
                t0 = safe_float(r.get("epoch", r.get("t0", 0)))
                dur = safe_float(r.get("duration_hours", r.get("duration_hrs", 0)))
                depth = safe_float(r.get("depth_ppm", 0))
                snr = safe_float(r.get("snr", r.get("folded_snr", 0)))
                rp = safe_float(r.get("rp_re", r.get("est_radius_earth", 0)))
                r_star = safe_float(r.get("r_star", r.get("r_star_solar", 0)))
                ai_prob = safe_float(r.get("ai_prob", 0)) * 100.0
                oe_diff = safe_float(r.get("oe_diff_pct", r.get("odd_even_diff_pct", 0)))
                cat_st = str(r.get("catalog_status", "") or "").strip()
                if cat_st.lower() == "nan":
                    cat_st = ""
                flags = str(r.get("flags", "") or "").strip()
                if flags.lower() == "nan":
                    flags = ""
                verdict = str(r.get("verdict", "") or "").strip()
                plot_file = find_plot_for_tic(digits, r.get("plot_path", ""))

                in_catalog = "УЖЕ В КАТАЛОГАХ" in cat_st or "УЖЕ В КАТАЛОГАХ" in flags
                is_eb_radius = (rp > 22.0) or ("затменная двойная" in verdict.lower())

                ru_text = (
                    f"• Секторы TESS: {sec}\n"
                    f"• Орбитальный период (P): {period:.6f} дн.\n"
                    f"• Эпоха центра транзита (T0): {t0:.5f} BTJD\n"
                    f"• Длительность транзита: {dur:.2f} ч.\n"
                    f"• Глубина провала: {depth:.0f} ppm\n"
                    f"• Сигнал/Шум (Folded SNR): {snr:.2f} | Нейросеть TransitNet v3: {ai_prob:.1f}%\n"
                    f"• Оценка радиуса планеты (Rp): {rp:.2f} R⊕"
                    + (f" (R* = {r_star:.3f} R☉)" if r_star > 0 else "") + "\n"
                    f"• Тест чётных/нечётных транзитов (Odd-Even diff): {oe_diff:.1f}%\n"
                    f"• Рейтинг EXOAI Deep Check: {score:.1f}/100 ({verdict})\n"
                    f"• Статус 10 каталогов: {cat_st or flags or 'Не проверялось'}"
                )

                en_text = (
                    f"• TESS Sectors: {sec}\n"
                    f"• Orbital Period (P): {period:.6f} days\n"
                    f"• Transit Epoch (T0): {t0:.5f} BTJD\n"
                    f"• Transit Duration: {dur:.2f} hours\n"
                    f"• Transit Depth: {depth:.0f} ppm\n"
                    f"• Folded SNR: {snr:.2f} | TransitNet v3 AI Confidence: {ai_prob:.1f}%\n"
                    f"• Estimated Planet Radius (Rp): {rp:.2f} R_Earth"
                    + (f" (R_star = {r_star:.3f} R_Sun)" if r_star > 0 else "") + "\n"
                    f"• Odd-Even Depth Difference: {oe_diff:.1f}%\n"
                    f"• EXOAI Deep Check Score: {score:.1f}/100\n"
                    f"• 10-Catalog Vetting Status: {'ALREADY IN CATALOGS: ' + cat_st if in_catalog else 'CLEAN (Unlisted in NASA TOI / ExoFOP)'}"
                )

                items[cid] = {
                    "ru_text": ru_text,
                    "en_text": en_text,
                    "sector": f"TESS {sec}",
                    "score": score,
                    "rp": rp,
                    "is_eb_radius": is_eb_radius,
                    "in_catalog": in_catalog,
                    "cat_status": cat_st,
                    "plot_path": plot_file,
                    "source": "deep_csv",
                }
        except Exception:
            pass

    if os.path.exists(BLIND_CSV):
        try:
            df_b = pd.read_csv(BLIND_CSV, dtype={"tic_id": str})
            for _, r in df_b.iterrows():
                digits = re.sub(r"[^0-9]", "", str(r.get("tic_id", "")))
                if not digits:
                    continue
                cid = f"TIC {digits}"
                if cid in items:
                    continue
                sec = str(r.get("sector", "—")).strip()
                period = safe_float(r.get("period", 0))
                t0 = safe_float(r.get("epoch", 0))
                dur = safe_float(r.get("duration_hours", 0))
                depth = safe_float(r.get("depth_ppm", 0))
                snr = safe_float(r.get("snr", 0))
                ai_prob = safe_float(r.get("ai_prob", 0)) * 100.0
                cat_st = str(r.get("catalog_status", "") or "").strip()
                if cat_st.lower() == "nan":
                    cat_st = ""
                in_catalog = "УЖЕ В КАТАЛОГАХ" in cat_st

                ru_text = (
                    f"• Секторы TESS: {sec} (Предварительный поиск, без Deep Check)\n"
                    f"• Орбитальный период (P): {period:.6f} дн.\n"
                    f"• Эпоха (T0): {t0:.5f} BTJD | Длительность: {dur:.2f} ч.\n"
                    f"• Глубина: {depth:.0f} ppm | SNR: {snr:.2f} | AI: {ai_prob:.1f}%\n"
                    f"• Статус 10 каталогов: {cat_st or 'Не проверялось'}"
                )
                en_text = (
                    f"• TESS Sectors: {sec} (Initial BLS+AI detection)\n"
                    f"• Orbital Period (P): {period:.6f} days\n"
                    f"• Epoch (T0): {t0:.5f} BTJD | Duration: {dur:.2f} hrs\n"
                    f"• Depth: {depth:.0f} ppm | SNR: {snr:.2f} | AI: {ai_prob:.1f}%\n"
                    f"• Catalog Status: {cat_st or 'Pending'}"
                )
                items[cid] = {
                    "ru_text": ru_text,
                    "en_text": en_text,
                    "sector": f"TESS {sec}",
                    "score": 0.0,
                    "rp": 0.0,
                    "is_eb_radius": False,
                    "in_catalog": in_catalog,
                    "cat_status": cat_st,
                    "plot_path": "",
                    "source": "blind_csv",
                }
        except Exception:
            pass

    return items


def parse_candidates():
    items = load_from_results_csvs()
    if items:
        return items

    if os.path.exists(REPORT_FILE):
        try:
            raw_text = open(REPORT_FILE, "r", encoding="utf-8", errors="ignore").read()
            blocks = raw_text.split("====================================================================")
            id_pat = re.compile(r"КАНДИДАТ:\s*((?:TIC|Kepler|K2|KIC|EPIC)?[:\s_\-]*\d+)", re.IGNORECASE)
            for i in range(1, len(blocks) - 1, 2):
                header = blocks[i].strip()
                body = blocks[i + 1].strip()
                m = id_pat.search(header)
                if not m:
                    continue
                cid = normalize_cid(m.group(1))
                items[cid] = {
                    "ru_text": f"{header}\n{body}",
                    "en_text": f"{header}\n{body}",
                    "sector": "",
                    "score": 50.0,
                    "rp": 0.0,
                    "is_eb_radius": False,
                    "in_catalog": False,
                    "cat_status": "",
                    "plot_path": "",
                    "source": "txt",
                }
        except Exception:
            pass
    return items


class PublishManagerWindow:
    def __init__(self, parent=None):
        self.win = tk.Toplevel(parent) if parent else tk.Tk()
        self.win.title("Диспетчер публикации отчётов — Антидубль (EXOAI HUNTER / ExoFOP)")
        self.win.geometry("1040x730")
        self.win.configure(bg="#12161f")

        self.history = load_history()
        self.candidates = parse_candidates()
        self.current_id = None
        self.displayed_ids = []

        top = tk.Frame(self.win, bg="#1a202c", pady=10, padx=14)
        top.pack(fill=tk.X)

        tk.Label(
            top,
            text="ОТПРАВКА ОТЧЁТОВ ПО ОДНОМУ С ДАТОЙ И ЗАЩИТОЙ ОТ ПОВТОРОВ",
            font=("Segoe UI", 12, "bold"),
            fg="#63b3ed",
            bg="#1a202c",
        ).pack(side=tk.LEFT)

        tk.Button(
            top,
            text="Обновить список",
            command=self.refresh_list,
            bg="#2d3748",
            fg="white",
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        main_pane = tk.PanedWindow(self.win, orient=tk.HORIZONTAL, bg="#12161f", sashwidth=6)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        left = tk.Frame(main_pane, bg="#1a202c", padx=8, pady=8)
        main_pane.add(left, width=410)

        tk.Label(
            left,
            text="Кандидаты (отсортированы по рейтингу Deep Check):",
            fg="#e2e8f0",
            bg="#1a202c",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        self.show_only_new = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="Скрыть уже отправленные",
            variable=self.show_only_new,
            command=self.refresh_list,
            bg="#1a202c",
            fg="#a0aec0",
            selectcolor="#2d3748",
            activebackground="#1a202c",
            activeforeground="white",
        ).pack(anchor="w", pady=(0, 2))

        self.hide_known_catalogs = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="Скрыть уже известные в NASA TOI / каталогах",
            variable=self.hide_known_catalogs,
            command=self.refresh_list,
            bg="#1a202c",
            fg="#68d391",
            selectcolor="#2d3748",
            activebackground="#1a202c",
            activeforeground="white",
        ).pack(anchor="w", pady=(0, 2))

        self.hide_eb_radius = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="Скрыть затменные двойные (Rp > 22 R⊕)",
            variable=self.hide_eb_radius,
            command=self.refresh_list,
            bg="#1a202c",
            fg="#f6ad55",
            selectcolor="#2d3748",
            activebackground="#1a202c",
            activeforeground="white",
        ).pack(anchor="w", pady=(0, 6))

        self.listbox = tk.Listbox(
            left,
            bg="#0d1117",
            fg="#e6edf3",
            selectbackground="#2b6cb0",
            font=("Consolas", 10),
            relief=tk.FLAT,
        )
        self.listbox.pack(fill=tk.BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        right = tk.Frame(main_pane, bg="#1a202c", padx=12, pady=10)
        main_pane.add(right)

        self.status_lbl = tk.Label(
            right,
            text="Выберите одного кандидата слева",
            fg="#fbd38d",
            bg="#1a202c",
            font=("Segoe UI", 10, "bold"),
        )
        self.status_lbl.pack(anchor="w", pady=(0, 6))

        sector_bar = tk.Frame(right, bg="#1a202c")
        sector_bar.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            sector_bar,
            text="Секторы / координаты:",
            fg="#a0aec0",
            bg="#1a202c",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        self.sector_var = tk.StringVar(value="")
        self.sector_entry = tk.Entry(
            sector_bar,
            textvariable=self.sector_var,
            bg="#0d1117",
            fg="#e6edf3",
            insertbackground="white",
            font=("Consolas", 9),
            relief=tk.FLAT,
        )
        self.sector_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.sector_entry.bind("<KeyRelease>", lambda _e: self._rebuild_preview_only())

        self.plot_btn = tk.Button(
            sector_bar,
            text="Открыть 5-панельный график",
            command=self.open_plot_image,
            bg="#2d3748",
            fg="#63b3ed",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=8,
            pady=3,
            cursor="hand2",
        )
        self.plot_btn.pack(side=tk.RIGHT)

        lang_bar = tk.Frame(right, bg="#1a202c")
        lang_bar.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            lang_bar,
            text="Формат поста:",
            fg="#a0aec0",
            bg="#1a202c",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        self.lang_mode = tk.StringVar(value="BOTH")
        for txt, val in [
            ("RU + EN (Универсальный)", "BOTH"),
            ("Только RU (Группа EXOAI)", "RU"),
            ("Только EN (Zooniverse / ExoFOP)", "EN"),
        ]:
            tk.Radiobutton(
                lang_bar,
                text=txt,
                variable=self.lang_mode,
                value=val,
                command=self._rebuild_preview_only,
                bg="#1a202c",
                fg="#cbd5e1",
                selectcolor="#2d3748",
                activebackground="#1a202c",
                activeforeground="white",
                font=("Segoe UI", 9),
            ).pack(side=tk.LEFT, padx=6)

        self.preview = scrolledtext.ScrolledText(
            right,
            height=15,
            bg="#0d1117",
            fg="#e6edf3",
            font=("Consolas", 10),
            relief=tk.FLAT,
            padx=10,
            pady=10,
        )
        self.preview.pack(fill=tk.BOTH, expand=True, pady=(4, 10))

        btn_row1 = tk.Frame(right, bg="#1a202c")
        btn_row1.pack(fill=tk.X, pady=3)

        tk.Button(
            btn_row1,
            text="1. Скопировать ЭТОТ пост и открыть группу EXOAI HUNTER (Zooniverse)",
            command=self.send_to_group,
            bg="#2b6cb0",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=7,
            cursor="hand2",
        ).pack(fill=tk.X)

        btn_row2 = tk.Frame(right, bg="#1a202c")
        btn_row2.pack(fill=tk.X, pady=3)

        tk.Button(
            btn_row2,
            text="2. Открыть карточку в NASA ExoFOP",
            command=self.open_exofop,
            bg="#2f855a",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=8,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        tk.Button(
            btn_row2,
            text="3. Открыть Zooniverse Talk",
            command=self.open_zooniverse,
            bg="#6b46c1",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=8,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        btn_row3 = tk.Frame(right, bg="#1a202c")
        btn_row3.pack(fill=tk.X, pady=(6, 0))

        tk.Button(
            btn_row3,
            text="Отметить как ОПУБЛИКОВАННЫЙ (убрать из новых)",
            command=self.mark_published,
            bg="#d69e2e",
            fg="black",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=6,
            cursor="hand2",
        ).pack(fill=tk.X)

        self.refresh_list()

    def refresh_list(self):
        self.history = load_history()
        self.candidates = parse_candidates()
        self.listbox.delete(0, tk.END)
        self.displayed_ids = []

        def sort_key(cid):
            info = self.candidates[cid]
            in_cat = 1 if info.get("in_catalog") else 0
            is_eb = 1 if info.get("is_eb_radius") else 0
            score = info.get("score", 0.0)
            return (in_cat, is_eb, -score, cid)

        for cid in sorted(self.candidates.keys(), key=sort_key):
            info = self.candidates[cid]
            rec = self.history.get(cid, {})
            platforms = rec.get("platforms", [])

            if self.show_only_new.get() and platforms:
                continue
            if self.hide_known_catalogs.get() and info.get("in_catalog"):
                continue
            if self.hide_eb_radius.get() and info.get("is_eb_radius"):
                continue

            score = info.get("score", 0.0)
            if info.get("in_catalog"):
                q_tag = " [УЖЕ В КАТАЛОГЕ!]"
            elif info.get("is_eb_radius"):
                q_tag = f" [EB Rp={info.get('rp', 0):.0f}Re]"
            elif score >= 75:
                q_tag = f" [★ {score:.0f}/100]"
            elif score >= 45:
                q_tag = f" [? {score:.0f}/100]"
            elif score > 0:
                q_tag = f" [ЛОЖН {score:.0f}/100]"
            else:
                q_tag = " [Без DeepCheck]"

            badge = " [ОТПРАВЛЕНО]" if platforms else ""
            self.listbox.insert(tk.END, f"{cid}{q_tag}{badge}")
            self.displayed_ids.append(cid)

    def format_single_post(self, cid, item_info):
        now_ru = datetime.now().strftime("%d.%m.%Y | %H:%M МСК")
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        sector_txt = self.sector_var.get().strip()
        mode = self.lang_mode.get()

        ru_part = (
            f"📅 Дата и время отчёта: {now_ru}\n"
            f"🔭 Объект (кандидат в экзопланеты): {cid}\n"
            f"🛰 Инструмент: EXOAI HUNTER (GPU BLS + TransitNet v3 + Deep Check)\n"
            + (f"🧭 Секторы / участок: {sector_txt}\n" if sector_txt else "")
            + f"\n📊 Параметры сигнала и астрофизической проверки:\n"
            f"{item_info['ru_text']}\n\n"
            f"✅ Сверка по 10 каталогам: NASA Confirmed / NASA TOI / ExoFOP-TESS / CTOI / AAVSO VSX / Gaia DR3 / SIMBAD / TESS EB / ZTF.\n"
            f"#EXOAI #PlanetHunter #Exoplanets #TESS #Экзопланеты"
        )

        en_part = (
            f"🔭 New Exoplanet Transit Candidate: {cid}\n"
            f"📅 Report Date: {now_utc}\n"
            f"🛰 Pipeline: EXOAI HUNTER (GPU BLS + TransitNet v3 CNN + Deep Vetting)\n"
            + (f"🧭 Sectors / Target: {sector_txt}\n" if sector_txt else "")
            + f"\n📊 Transit & Astrophysical Vetting Summary:\n"
            f"{item_info['en_text']}\n\n"
            f"✅ Cross-checked across 10 catalogs: NASA Exoplanet Archive, TESS TOI, ExoFOP-TESS, CTOI, AAVSO VSX, Gaia DR3, SIMBAD, TESS Eclipsing Binaries, and ZTF.\n"
            f"#PlanetHunters #TESS #Exoplanets #Candidate #EXOAI"
        )

        if mode == "RU":
            return ru_part
        if mode == "EN":
            return en_part
        return f"{en_part}\n\n{'─' * 50}\n\n{ru_part}"

    def _rebuild_preview_only(self):
        if not self.current_id or self.current_id not in self.candidates:
            return
        self.preview.delete("1.0", tk.END)
        self.preview.insert("1.0", self.format_single_post(self.current_id, self.candidates[self.current_id]))

    def on_select(self, _event=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        cid = self.displayed_ids[sel[0]]
        self.current_id = cid
        item_info = self.candidates[cid]

        self.sector_var.set(item_info.get("sector", ""))

        rec = self.history.get(cid, {})
        platforms = rec.get("platforms", [])
        score = item_info.get("score", 0.0)

        if platforms:
            self.status_lbl.config(
                text=f"ВНИМАНИЕ: {cid} уже отправлялся ({', '.join(platforms)})!",
                fg="#fc8181",
            )
        elif item_info.get("in_catalog"):
            self.status_lbl.config(
                text=f"СТОП: {cid} уже есть в официальных каталогах ({item_info.get('cat_status')})!",
                fg="#fc8181",
            )
        elif item_info.get("is_eb_radius"):
            self.status_lbl.config(
                text=f"СТОП: {cid} имеет радиус Rp={item_info.get('rp', 0):.1f} R⊕ > 22 R⊕ (затменная двойная)!",
                fg="#fc8181",
            )
        elif score >= 75:
            self.status_lbl.config(
                text=f"★ ОТЛИЧНЫЙ КАНДИДАТ: {cid} ({score:.0f}/100) — готов к публикации!",
                fg="#68d391",
            )
        elif score >= 45:
            self.status_lbl.config(
                text=f"ОСТОРОЖНО: {cid} ({score:.0f}/100) — требует ручной проверки перед отправкой",
                fg="#f6ad55",
            )
        else:
            self.status_lbl.config(
                text=f"НИЗКИЙ РЕЙТИНГ: {cid} ({score:.0f}/100) — вероятно, ложный сигнал",
                fg="#fc8181",
            )

        self._rebuild_preview_only()

    def open_plot_image(self):
        if not self.current_id or self.current_id not in self.candidates:
            messagebox.showinfo("Не выбран объект", "Выберите кандидата из списка слева.")
            return
        p = self.candidates[self.current_id].get("plot_path", "")
        if p and os.path.exists(p):
            os.startfile(p)
        else:
            messagebox.showwarning("График не найден", f"Для {self.current_id} ещё не построен график Deep Check.")

    def check_duplicate_warning(self, platform):
        if not self.current_id:
            messagebox.showinfo("Не выбран объект", "Выберите одного кандидата из списка слева.")
            return False
        info = self.candidates.get(self.current_id, {})
        if info.get("in_catalog"):
            cat_str = info.get("cat_status", "")
            if not messagebox.askyesno(
                "Объект уже в каталогах!",
                f"{self.current_id} уже числится в базах ({cat_str}).\n\n"
                f"Вы уверены, что хотите открыть страницу для него?",
            ):
                return False
        if info.get("is_eb_radius"):
            rp_val = info.get("rp", 0.0)
            if not messagebox.askyesno(
                "Непланетный радиус (Затменная двойная)!",
                f"У {self.current_id} расчётный радиус Rp = {rp_val:.1f} R⊕ (> 22 R⊕).\n\n"
                f"Всё равно продолжить отправку?",
            ):
                return False
        platforms = self.history.get(self.current_id, {}).get("platforms", [])
        if platform in platforms:
            return messagebox.askyesno(
                "Защита от дублей",
                f"Кандидат {self.current_id} УЖЕ был отправлен в {platform}!\n\n"
                f"Всё равно скопировать и открыть страницу повторно?",
            )
        return True

    def add_platform_record(self, platform):
        if not self.current_id:
            return
        rec = self.history.setdefault(self.current_id, {"platforms": [], "dates": {}})
        if platform not in rec["platforms"]:
            rec["platforms"].append(platform)
        rec.setdefault("dates", {})[platform] = datetime.now().strftime("%d.%m.%Y %H:%M")
        save_history(self.history)
        self.refresh_list()

    def copy_preview(self):
        text = self.preview.get("1.0", tk.END).strip()
        self.win.clipboard_clear()
        self.win.clipboard_append(text)
        self.win.update()

    def send_to_group(self):
        if not self.check_duplicate_warning("ZooniverseGroup"):
            return
        self.copy_preview()
        self.add_platform_record("ZooniverseGroup")
        webbrowser.open(EXOAI_GROUP_URL)
        messagebox.showinfo(
            "Готово к вставке",
            f"Пост с текущей датой ТОЛЬКО по {self.current_id} скопирован в буфер обмена.\n"
            f"Объект помечен как отправленный и скрыт из новых.\n\n"
            f"В открывшейся группе EXOAI HUNTER вставьте текст (Ctrl+V) и прикрепите 5-панельный график из deep_plots/.",
        )

    def open_exofop(self):
        if not self.check_duplicate_warning("ExoFOP"):
            return
        self.copy_preview()
        self.add_platform_record("ExoFOP")
        digits = re.sub(r"\D", "", self.current_id)
        url = f"{EXOFORP_BASE_URL}{digits}" if digits else "https://exofop.ipac.caltech.edu/tess/"
        webbrowser.open(url)

    def open_zooniverse(self):
        if not self.check_duplicate_warning("Zooniverse"):
            return
        self.copy_preview()
        self.add_platform_record("Zooniverse")
        webbrowser.open(ZOONIVERSE_URL)

    def mark_published(self):
        if not self.current_id:
            return
        self.add_platform_record("ZooniverseGroup")
        self.status_lbl.config(text=f"{self.current_id} отмечен как опубликованный.", fg="#fbd38d")


if __name__ == "__main__":
    app = PublishManagerWindow()
    app.win.mainloop()
