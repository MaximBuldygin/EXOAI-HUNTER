import os
import re
import sys
import time
import json
import shutil
import traceback
import subprocess
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

try:
    import winsound
except ImportError:
    winsound = None

# ==============================================================================
#  INTERNAL WORKER DISPATCHER FOR PYINSTALLER (.EXE) — UTF-8 + SAFE ERROR CATCH
# ==============================================================================
if "--run-worker" in sys.argv:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass
    idx = sys.argv.index("--run-worker")
    script_name = sys.argv[idx + 1]
    worker_args = sys.argv[idx + 2:]
    bundle_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    target_script = os.path.join(bundle_dir, script_name)
    if not os.path.exists(target_script):
        target_script = os.path.join(os.getcwd(), script_name)
    sys.argv = [target_script] + worker_args
    try:
        with open(target_script, "r", encoding="utf-8") as f:
            code = compile(f.read(), target_script, "exec")
        exec(code, {"__name__": "__main__", "__file__": target_script})
        sys.exit(0)
    except SystemExit as se:
        sys.exit(se.code if se.code is not None else 0)
    except Exception as exc:
        print(f"\n[WARN] Сетевой сбой или ошибка в модуле {script_name}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)

# ==============================================================================
#  MAIN GUI APPLICATION v4.0.2 (17 DATABASES + LIVE PROGRESS & ETA + AUTO-HUNT)
# ==============================================================================
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
    BUNDLE_DIR = getattr(sys, "_MEIPASS", BASE_DIR)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    BUNDLE_DIR = BASE_DIR

BG_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "exoai_bg_transit.png")

CACHE_DIRS = [
    os.path.join(BASE_DIR, "fits_cache"),
    os.path.join(BASE_DIR, "npz_cache"),
    os.path.join(BASE_DIR, "tpf_cache"),
    os.path.join(BASE_DIR, "mastDownload"),
    os.path.expanduser("~/.lightkurve/cache"),
]
MAX_CACHE_GB = 2.0
SETTINGS_FILE = os.path.join(BASE_DIR, "gui_settings.json")

I18N = {
    "EN": {
        "title": "EXOAI HUNTER v4.0.2 — RTX 3060 / TransitNet v4 (17 Surveys + CLARET-41)",
        "header": "EXOAI HUNTER v4.0.2 | TransitNet v4 + 17 Archives",
        "cache_fmt": "FITS/TPF Cache: {gb:.2f} / {lim:.1f} GB",
        "sector_lbl": "TESS Sector:",
        "limit_lbl": "Star Limit:",
        "tic_lbl": "TIC ID (Single Check):",
        "btn_autohunt": "★ AUTO-HUNT v4.0.2 (Search -> 17 DBs -> Deep Check -> TPF Centroid -> HTML)",
        "btn_autohunt_run": "★ AUTO-HUNT v4.0.2 RUNNING...",
        "btn_autopilot": "1. Sector Autopilot (New)",
        "btn_single_tic": "2. Full Check 1 TIC (From Scratch)",
        "btn_deep_cent": "3. Deep Check + Centroid (TIC)",
        "btn_17bases": "4. Cross-Check 17 Catalogs (All)",
        "btn_html": "5. Build HTML Report (17 DBs)",
        "btn_train": "6. Fine-Tune AI + Active Learning",
        "btn_open_html": "Open HTML Report",
        "btn_clean_cache": "Clear Cache (<2 GB)",
        "btn_stop": "STOP",
        "lang_btn": "Language: EN (Switch to RU)",
        "prog_idle": "Status: Ready (verified_registry.csv active)",
        "busy_title": "Busy",
        "busy_msg": "Please wait for the current task to finish or press STOP.",
        "err_not_found": "[ERROR] Script not found: {path}\n",
        "err_no_tic": "Please enter a valid numeric TIC ID.",
        "err_no_html": "HTML report not found yet. Run '5. Build HTML Report' first.",
        "stop_msg": "\n[STOP] Process terminated by user.\n",
        "cache_clean_msg": "[CACHE] {mode}: freed {freed:.1f} MB | remaining: {rem:.1f} MB\n",
        "mode_wipe": "Full Wipe",
        "mode_limit": "Limit {lim:.1f} GB",
        "auto_clean_train": "[AUTO-CLEAN] TransitNet v4 training complete. Wiping temporary FITS/TPF cache...\n",
        "html_opened": "[HTML] Opened report in browser: {path}\n",
        "gold_status": "★ GOLD CANDIDATE DETECTED! Check results/ and HTML report.",
        "autohunt_start": "\n>>> [v4.0.2] STARTING FULL AUTO-HUNT CYCLE (Sector {sec}, Limit {lim})...\n",
        "autohunt_done": "\n<<< [v4.0.2] FULL AUTO-HUNT CYCLE COMPLETED!\n",
    },
    "RU": {
        "title": "EXOAI HUNTER v4.0.2 — RTX 3060 / TransitNet v4 (17 баз + CLARET-41)",
        "header": "EXOAI HUNTER v4.0.2 | TransitNet v4 + 17 баз",
        "cache_fmt": "Кэш FITS/TPF: {gb:.2f} / {lim:.1f} ГБ",
        "sector_lbl": "Сектор TESS:",
        "limit_lbl": "Лимит звёзд:",
        "tic_lbl": "TIC ID (для одиночной проверки):",
        "btn_autohunt": "★ АВТО-ОХОТА v4.0.2 (Поиск -> 17 баз -> Deep Check -> TPF Центроид -> HTML)",
        "btn_autohunt_run": "★ АВТО-ОХОТА v4.0.2 ВЫПОЛНЯЕТСЯ...",
        "btn_autopilot": "1. Автопилот сектора (новые)",
        "btn_single_tic": "2. Проверить 1 TIC с нуля (полный)",
        "btn_deep_cent": "3. Deep Check + Центроид (TIC)",
        "btn_17bases": "4. Сверка 17 баз (вся очередь)",
        "btn_html": "5. Собрать HTML (17 баз)",
        "btn_train": "6. Дообучить ИИ (Active Learning)",
        "btn_open_html": "Открыть HTML-отчёт",
        "btn_clean_cache": "Очистить кэш (<2 ГБ)",
        "btn_stop": "СТОП",
        "lang_btn": "Язык: RU (Переключить на EN)",
        "prog_idle": "Статус: Готово к работе (реестр verified_registry.csv активен)",
        "busy_title": "Занято",
        "busy_msg": "Дождитесь завершения текущего процесса или нажмите СТОП.",
        "err_not_found": "[ОШИБКА] Скрипт не найден: {path}\n",
        "err_no_tic": "Введите числовой номер TIC ID.",
        "err_no_html": "Файл отчёта ещё не создан. Нажмите '5. Собрать HTML (17 баз)'.",
        "stop_msg": "\n[СТОП] Процесс принудительно остановлен.\n",
        "cache_clean_msg": "[CACHE] {mode}: освобождено {freed:.1f} МБ | остаток кэша: {rem:.1f} МБ\n",
        "mode_wipe": "Полная очистка",
        "mode_limit": "Лимит {lim:.1f} ГБ",
        "auto_clean_train": "[AUTO-CLEAN] Дообучение TransitNet v4 завершено. Полная очистка кэша...\n",
        "html_opened": "[HTML] Открываю в браузере: {path}\n",
        "gold_status": "★ ОБНАРУЖЕН ЗОЛОТОЙ КАНДИДАТ! Проверьте results/ и HTML-отчёт.",
        "autohunt_start": "\n>>> [v4.0.2] ЗАПУСК ПОЛНОГО ЦИКЛА АВТО-ОХОТЫ (Сектор {sec}, Лимит {lim})...\n",
        "autohunt_done": "\n<<< [v4.0.2] ПОЛНЫЙ ЦИКЛ АВТО-ОХОТЫ ЗАВЕРШЁН!\n",
    },
}


def load_lang():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data.get("lang") in ("EN", "RU"):
                    return data["lang"]
        except Exception:
            pass
    return "RU"


def save_lang(lang):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump({"lang": lang}, f)
    except Exception:
        pass


def get_cache_size_bytes():
    total = 0
    for cdir in CACHE_DIRS:
        if os.path.exists(cdir):
            for root, _, files in os.walk(cdir):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
    return total


def enforce_cache_limit(limit_gb=MAX_CACHE_GB, wipe_all=False, log_cb=None, lang="RU"):
    limit_bytes = int(limit_gb * (1024 ** 3))
    entries = []
    for cdir in CACHE_DIRS:
        if not os.path.exists(cdir):
            continue
        for root, _, files in os.walk(cdir):
            for f in files:
                if f.lower().endswith((".fits", ".tpf", ".npz", ".fz", ".tmp")):
                    fp = os.path.join(root, f)
                    try:
                        st = os.stat(fp)
                        entries.append((st.st_mtime, st.st_size, fp))
                    except OSError:
                        pass
    entries.sort(key=lambda x: x[0])
    total_size = sum(x[1] for x in entries)
    freed = 0
    for _, size, fp in entries:
        if wipe_all or total_size > limit_bytes:
            try:
                os.remove(fp)
                total_size -= size
                freed += size
            except OSError:
                pass
        else:
            break
    for cdir in CACHE_DIRS:
        if os.path.exists(cdir):
            for root, dirs, _ in os.walk(cdir, topdown=False):
                for d in dirs:
                    dp = os.path.join(root, d)
                    try:
                        if not os.listdir(dp):
                            os.rmdir(dp)
                    except OSError:
                        pass
    if log_cb:
        tr = I18N[lang]
        mode_str = tr["mode_wipe"] if wipe_all else tr["mode_limit"].format(lim=limit_gb)
        log_cb(tr["cache_clean_msg"].format(mode=mode_str, freed=freed / (1024 ** 2), rem=max(0, total_size) / (1024 ** 2)))


def ensure_procedural_space_bg(width=1280, height=840):
    try:
        import numpy as np
        from PIL import Image, ImageFilter, ImageEnhance
        assets_dir = os.path.join(BASE_DIR, "assets")
        os.makedirs(assets_dir, exist_ok=True)
        if not os.path.exists(BG_IMAGE_PATH):
            y, x = np.mgrid[0:height, 0:width].astype(np.float32)
            bg_r = 5.0 + 7.0 * (1.0 - y / height)
            bg_g = 9.0 + 11.0 * (1.0 - y / height)
            bg_b = 20.0 + 22.0 * (1.0 - y / height)
            cx, cy = width * 0.78, height * 0.22
            r_star = min(width, height) * 0.25
            dx, dy = x - cx, y - cy
            dist, angle = np.hypot(dx, dy), np.arctan2(dy, dx)
            rays = 0.65 + 0.20 * np.sin(5 * angle + 0.4) + 0.15 * np.cos(11 * angle - 0.9)
            corona = np.exp(-np.maximum(0.0, dist - r_star * 0.85) / (r_star * 0.75)) * rays
            glow = np.exp(-dist / (r_star * 2.1))
            inside = dist <= r_star
            mu = np.zeros_like(dist)
            mu[inside] = np.sqrt(np.clip(1.0 - (dist[inside] / r_star) ** 2, 0.0, 1.0))
            ld = 1.0 - 0.48 * (1.0 - mu) - 0.18 * (1.0 - mu) ** 2
            aa = np.clip((r_star + 2.0 - dist) / 3.0, 0.0, 1.0)
            r_ch = bg_r + glow * 95 + corona * 175 + aa * (255 * ld)
            g_ch = bg_g + glow * 36 + corona * 82 + aa * (168 * (ld ** 1.15))
            b_ch = bg_b + glow * 12 + corona * 24 + aa * (52 * (ld ** 1.45))
            px, py, rp = cx - r_star * 0.42, cy + r_star * 0.16, r_star * 0.175
            pm = np.clip((np.hypot(x - px, y - py) - (rp - 1.5)) / 2.5, 0.0, 1.0)
            r_ch, g_ch, b_ch = r_ch * pm, g_ch * pm, b_ch * pm
            arr = np.stack([np.clip(r_ch, 0, 255), np.clip(g_ch, 0, 255), np.clip(b_ch, 0, 255)], axis=-1).astype(np.uint8)
            Image.fromarray(arr).filter(ImageFilter.GaussianBlur(0.45)).save(BG_IMAGE_PATH)
        img = Image.open(BG_IMAGE_PATH).convert("RGB").resize((width, height), Image.LANCZOS)
        return ImageEnhance.Brightness(img).enhance(0.88)
    except Exception:
        return None


class ExoAIHunterGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.lang = load_lang()
        self.geometry("1120x780")
        self.configure(bg="#0f172a")
        self.proc = None
        self.stop_flag = False
        self.autohunt_active = False
        self.alerted_tics = set()
        self.step_start_ts = None
        self._build_ui()
        self.apply_language()
        self.after(400, self._check_cache_on_start)
        self.after(1000, self._tick_timer)

    def toggle_bg_star(self):
        self._bg_on = not getattr(self, "_bg_on", True)
        self.bg_btn.config(text="Фон: Вкл" if self._bg_on else "Фон: Выкл")
        if self._log_bg_item is not None:
            self.log_canvas.itemconfigure(self._log_bg_item, state="normal" if self._bg_on else "hidden")

    def _tick_timer(self):
        if self.proc and self.proc.poll() is None and self.step_start_ts:
            el = int(time.time() - self.step_start_ts)
            cur = self.prog_lbl.cget("text").split(" [TIME:")[0]
            self.prog_lbl.config(text=f"{cur} [TIME: {el//60:02d}:{el%60:02d}]")
        self.after(1000, self._tick_timer)

    def tr(self, key):
        return I18N[self.lang][key]

    def _build_ui(self):
        try:
            from PIL import ImageTk
            pil_img = ensure_procedural_space_bg(1280, 840)
            if pil_img is not None:
                self._bg_photo = ImageTk.PhotoImage(pil_img)
                tk.Label(self, image=self._bg_photo, bd=0).place(x=0, y=0, relwidth=1, relheight=1)
        except Exception:
            pass

        header = tk.Frame(self, bg="#1e293b", pady=10, padx=15)
        header.pack(fill="x")

        self.header_lbl = tk.Label(header, font=("Segoe UI", 15, "bold"), fg="#38bdf8", bg="#1e293b")
        self.header_lbl.pack(side="left")

        right_hdr = tk.Frame(header, bg="#1e293b")
        right_hdr.pack(side="right")

        self.lang_btn = tk.Button(
            right_hdr,
            bg="#334155",
            fg="#f8fafc",
            activebackground="#475569",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            command=self.toggle_language,
        )
        self.bg_btn = tk.Button(
            right_hdr,
            bg="#1e293b",
            fg="#fbbf24",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=8,
            pady=4,
            text="Фон: Вкл",
            command=self.toggle_bg_star,
        )
        self.bg_btn.pack(side="left", padx=(0, 8))
        self.lang_btn.pack(side="left", padx=(0, 14))

        self.cache_lbl = tk.Label(right_hdr, font=("Segoe UI", 10, "bold"), fg="#a7f3d0", bg="#1e293b")
        self.cache_lbl.pack(side="left")

        ctrl = tk.Frame(self, bg="#0f172a", pady=8, padx=15)
        ctrl.pack(fill="x")

        self.sector_lbl = tk.Label(ctrl, fg="#e2e8f0", bg="#0f172a", font=("Segoe UI", 10))
        self.sector_lbl.grid(row=0, column=0, padx=5)
        self.sector_var = tk.StringVar(value="85")
        tk.Entry(ctrl, textvariable=self.sector_var, width=8, font=("Segoe UI", 10)).grid(row=0, column=1, padx=5)

        self.limit_lbl = tk.Label(ctrl, fg="#e2e8f0", bg="#0f172a", font=("Segoe UI", 10))
        self.limit_lbl.grid(row=0, column=2, padx=5)
        self.limit_var = tk.StringVar(value="100")
        tk.Entry(ctrl, textvariable=self.limit_var, width=8, font=("Segoe UI", 10)).grid(row=0, column=3, padx=5)

        self.tic_lbl = tk.Label(ctrl, fg="#e2e8f0", bg="#0f172a", font=("Segoe UI", 10))
        self.tic_lbl.grid(row=0, column=4, padx=5)
        self.tic_var = tk.StringVar(value="271971130")
        tk.Entry(ctrl, textvariable=self.tic_var, width=14, font=("Segoe UI", 10)).grid(row=0, column=5, padx=5)

        autohunt_frame = tk.Frame(self, bg="#0f172a", padx=15, pady=2)
        autohunt_frame.pack(fill="x")

        self.autohunt_btn = tk.Button(
            autohunt_frame,
            bg="#f59e0b",
            fg="#0f172a",
            activebackground="#fbbf24",
            activeforeground="#0f172a",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=12,
            pady=8,
            cursor="hand2",
            command=self.run_full_autohunt,
        )
        self.autohunt_btn.pack(fill="x", padx=5)

        btns = tk.Frame(self, bg="#0f172a", padx=15, pady=4)
        btns.pack(fill="x")

        self.btn_widgets = {}
        specs = [
            ("btn_autopilot", "#0284c7", self.run_sector_autopilot, 0, 0),
            ("btn_single_tic", "#2563eb", self.run_single_tic_full, 0, 1),
            ("btn_deep_cent", "#7c3aed", self.run_deep_and_centroid, 0, 2),
            ("btn_17bases", "#1d4ed8", lambda: self.run_script("recheck_all.py"), 1, 0),
            ("btn_html", "#059669", self.run_build_and_open_html, 1, 1),
            ("btn_train", "#d97706", self.run_train_v4, 1, 2),
            ("btn_open_html", "#0d9488", self.open_html_report, 2, 0),
            ("btn_clean_cache", "#475569", self.manual_clean_cache, 2, 1),
            ("btn_stop", "#dc2626", self.stop_process, 2, 2),
        ]

        for key, color, cmd, r, c in specs:
            b = tk.Button(
                btns,
                bg=color,
                fg="white",
                activebackground=color,
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                padx=10,
                pady=7,
                cursor="hand2",
                command=cmd,
            )
            b.grid(row=r, column=c, padx=5, pady=4, sticky="ew")
            self.btn_widgets[key] = b

        for c in range(3):
            btns.columnconfigure(c, weight=1)

        prog_frame = tk.Frame(self, bg="#0f172a", padx=20, pady=4)
        prog_frame.pack(fill="x")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Exo.Horizontal.TProgressbar",
            troughcolor="#1e293b",
            background="#10b981",
            bordercolor="#334155",
            lightcolor="#34d399",
            darkcolor="#059669",
        )

        self.prog_var = tk.DoubleVar(value=0.0)
        self.prog_bar = ttk.Progressbar(
            prog_frame,
            variable=self.prog_var,
            maximum=100.0,
            style="Exo.Horizontal.TProgressbar",
        )
        self.prog_bar.pack(fill="x", pady=(0, 3))

        self.prog_lbl = tk.Label(
            prog_frame,
            fg="#94a3b8",
            bg="#0f172a",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.prog_lbl.pack(fill="x")

        log_frame = tk.Frame(self, bg="#0f172a", padx=15, pady=6)
        log_frame.pack(fill="both", expand=True)

        self.log_canvas = tk.Canvas(log_frame, bg="#020617", highlightthickness=0)
        sb = tk.Scrollbar(log_frame, command=self.log_canvas.yview)
        self.log_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_canvas.pack(side="left", fill="both", expand=True)
        self._log_lines = []
        self._log_bg_item = None
        try:
            from PIL import ImageTk
            pil_log_bg = ensure_procedural_space_bg(1120, 520)
            if pil_log_bg is not None:
                self._log_bg_photo = ImageTk.PhotoImage(pil_log_bg)
                self._log_bg_item = self.log_canvas.create_image(0, 0, anchor="nw", image=self._log_bg_photo)
        except Exception:
            pass
        self._last_bg_sz = (0, 0)

        def _on_rsz(ev):
            if not getattr(self, "_bg_on", True) or ev.width < 120 or ev.height < 120:
                return
            if abs(ev.width - self._last_bg_sz[0]) < 25 and abs(ev.height - self._last_bg_sz[1]) < 25:
                return
            self._last_bg_sz = (ev.width, ev.height)
            if os.path.exists(BG_IMAGE_PATH):
                try:
                    os.remove(BG_IMAGE_PATH)
                except OSError:
                    pass
            im = ensure_procedural_space_bg(ev.width, ev.height)
            if im is not None:
                from PIL import ImageTk
                self._log_bg_photo = ImageTk.PhotoImage(im)
                if self._log_bg_item is not None:
                    self.log_canvas.itemconfig(self._log_bg_item, image=self._log_bg_photo)
                else:
                    self._log_bg_item = self.log_canvas.create_image(0, 0, anchor="nw", image=self._log_bg_photo)
                self.log_canvas.tag_lower(self._log_bg_item)

        self.log_canvas.bind("<Configure>", _on_rsz)

    def toggle_language(self):
        self.lang = "RU" if self.lang == "EN" else "EN"
        save_lang(self.lang)
        self.apply_language()

    def apply_language(self):
        self.title(self.tr("title"))
        self.header_lbl.config(text=self.tr("header"))
        self.lang_btn.config(text=self.tr("lang_btn"))
        self.sector_lbl.config(text=self.tr("sector_lbl"))
        self.limit_lbl.config(text=self.tr("limit_lbl"))
        self.tic_lbl.config(text=self.tr("tic_lbl"))
        self.prog_lbl.config(text=self.tr("prog_idle"))
        self.autohunt_btn.config(
            text=self.tr("btn_autohunt_run") if self.autohunt_active else self.tr("btn_autohunt")
        )
        for key, btn in self.btn_widgets.items():
            btn.config(text=self.tr(key))
        self.update_cache_label()

    def _parse_and_update_progress(self, line: str):
        m = re.search(r"\[PROGRESS(?:\s+(\d+)/(\d+)\s*\|\s*(\d+)%|\]\s*(\d+)/(\d+))", line)
        if not m:
            return
        if m.group(1) and m.group(2):
            cur = int(m.group(1))
            tot = max(1, int(m.group(2)))
            pct = float(m.group(3)) if m.group(3) else (100.0 * cur / tot)
        else:
            cur = int(m.group(4))
            tot = max(1, int(m.group(5)))
            pct = 100.0 * cur / tot

        self.prog_var.set(min(100.0, max(0.0, pct)))
        eta_str = ""
        if self.step_start_ts and cur > 0 and tot > cur:
            elapsed = max(0.1, time.time() - self.step_start_ts)
            rem_sec = int((elapsed / cur) * (tot - cur))
            mins, secs = divmod(rem_sec, 60)
            eta_str = f" | ETA: {mins:02d}:{secs:02d}"

        clean_tail = re.sub(r"^\[PROGRESS[^\]]*\]\s*", "", line.strip())
        self.prog_lbl.config(
            text=f"Прогресс: {cur}/{tot} ({pct:.0f}%){eta_str} — {clean_tail}",
            fg="#38bdf8",
        )

    def _detect_tag(self, line):
        up = line.upper()
        if any(k in up for k in ["КАНДИДАТ", "CANDIDATE!", "ON-TARGET", "100%_CLEAN", "SUCCESS", "ГОТОВО", "ЗАВЕРШЕНО", "GOLD", "CLEAN", "100%", "U-SHAPE", "SCORE = 7", "SCORE = 8", "SCORE = 9"]):
            return "green"
        if any(k in up for k in ["[ОШИБКА]", "[ERROR]", "[СБОЙ]", "OFF-TARGET", "[СТОП]", "[STOP]", "CONTAMINATED", "ОТСЕЯН", "REJECT", "V-SHAPE"]):
            return "red"
        if any(k in up for k in ["[CACHE]", "[AUTO-CLEAN]", "WARNING", "ПРЕДУПРЕЖДЕНИЕ", "[WARN]", "TIMEOUT", "ОРБИТА:", "ФОТОМЕТРИЯ:", "ФИЗИКА:", "ОБЗОРЫ:"]):
            return "yellow"
        if any(k in up for k in [">>>", "<<<", "[ЭТАП", "[CENTROID]", "[HTML]", "[PROGRESS", "[MIRROR-ROUTER]", "[РЕЕСТР]", "ЗВЕЗДА:", "[БАЗА:"]):
            return "blue"
        return "default"

    def _check_gold_alert(self, line):
        up = line.upper()
        is_gold = (
            "GOLD_CANDIDATE" in up
            or "GOLD CANDIDATE" in up
            or "ЗОЛОТОЙ КАНДИДАТ" in up
            or ("SCORE =" in up and "PASS_CANDIDATE" in up and any(f"SCORE = {s}" in up for s in range(75, 101)))
        )
        if not is_gold:
            return
        key = line.strip()
        if key in self.alerted_tics:
            return
        self.alerted_tics.add(key)

        # Non-blocking audio + status banner highlight (no modal popup interruption)
        if winsound:
            try:
                winsound.Beep(1046, 140)
                winsound.Beep(1318, 140)
                winsound.Beep(1568, 220)
            except Exception:
                pass

        self.prog_lbl.config(text=f"{self.tr('gold_status')} ({key})", fg="#34d399")

    def log(self, text):
        self.after(0, self._append_log, text)

    def _append_log(self, text):
        tag_colors = {"green": "#34d399", "blue": "#38bdf8", "yellow": "#fbbf24", "red": "#f87171", "default": "#f8fafc"}
        for line in text.splitlines(keepends=True):
            self._parse_and_update_progress(line)
            tag = self._detect_tag(line)
            clean_l = line.rstrip("\r\n")
            y_pos = 14 + len(self._log_lines) * 18
            self.log_canvas.create_text(13, y_pos + 1, anchor="nw", text=clean_l, fill="#000000", font=("Consolas", 10, "bold"))
            self.log_canvas.create_text(12, y_pos, anchor="nw", text=clean_l, fill=tag_colors.get(tag, "#f8fafc"), font=("Consolas", 10, "bold"))
            self._log_lines.append(clean_l)
            self._check_gold_alert(line)
        total_h = max(460, 24 + len(self._log_lines) * 18)
        self.log_canvas.configure(scrollregion=(0, 0, 1100, total_h))
        if self._log_bg_item is not None:
            self.log_canvas.coords(self._log_bg_item, 0, max(0, total_h - 520))
        self.log_canvas.yview_moveto(1.0)

    def update_cache_label(self):
        gb = get_cache_size_bytes() / (1024 ** 3)
        color = "#fca5a5" if gb > MAX_CACHE_GB else "#a7f3d0"
        self.cache_lbl.config(text=self.tr("cache_fmt").format(gb=gb, lim=MAX_CACHE_GB), fg=color)

    def _check_cache_on_start(self):
        enforce_cache_limit(MAX_CACHE_GB, wipe_all=False, log_cb=self.log, lang=self.lang)
        self.update_cache_label()

    def manual_clean_cache(self):
        enforce_cache_limit(MAX_CACHE_GB, wipe_all=True, log_cb=self.log, lang=self.lang)
        self.update_cache_label()

    def _resolve_script(self, script_name):
        p1 = os.path.join(BASE_DIR, script_name)
        if os.path.exists(p1):
            return p1
        p2 = os.path.join(BUNDLE_DIR, script_name)
        if os.path.exists(p2):
            return p2
        return None

    def _get_valid_deep_check_args(self, tic=None, only_new=False):
        if tic:
            return ["--tic", str(tic)]
        args = ["--input", "results/rechecked_candidates.csv"]
        if only_new:
            args.append("--only-new")
        csv_17 = os.path.join(BASE_DIR, "results", "final_13_catalogs_checked.csv")
        if os.path.exists(csv_17):
            args.extend(["--csv", csv_17])
        return args

    def run_script(self, script_name, args=None, on_done=None):
        if self.proc and self.proc.poll() is None:
            messagebox.showwarning(self.tr("busy_title"), self.tr("busy_msg"))
            return

        script_path = self._resolve_script(script_name)
        if not script_path:
            self.log(self.tr("err_not_found").format(path=script_name))
            return

        self.stop_flag = False
        self.step_start_ts = time.time()
        self.prog_var.set(0.0)
        self.prog_lbl.config(text=f"Выполняется: {script_name}...", fg="#fbbf24")

        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--run-worker", script_name] + (args or [])
        else:
            cmd = [sys.executable, "-u", script_path] + (args or [])

        self.log(f"\n>>> RUN: {' '.join(cmd)}\n")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        def worker():
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self.proc = subprocess.Popen(
                    cmd,
                    cwd=BASE_DIR,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=creationflags,
                )
                for line in self.proc.stdout:
                    self.log(line)
                rc = self.proc.wait()
                self.log(f"<<< DONE ({script_name}), exit={rc}\n")
                self.after(0, lambda: self.prog_var.set(100.0 if rc == 0 else self.prog_var.get()))
                self.after(0, lambda: self.prog_lbl.config(text=self.tr("prog_idle"), fg="#94a3b8"))
                enforce_cache_limit(MAX_CACHE_GB, wipe_all=False, log_cb=self.log, lang=self.lang)
                self.after(0, self.update_cache_label)
                if on_done and rc == 0 and not self.stop_flag:
                    on_done()
                elif self.autohunt_active:
                    self._finish_autohunt()
            except Exception as e:
                self.log(f"[ERROR] {e}\n")
                if self.autohunt_active:
                    self._finish_autohunt()

        threading.Thread(target=worker, daemon=True).start()

    def _finish_autohunt(self):
        self.autohunt_active = False
        self.after(
            0,
            lambda: self.autohunt_btn.config(state="normal", text=self.tr("btn_autohunt")),
        )

    def run_full_autohunt(self):
        if (self.proc and self.proc.poll() is None) or self.autohunt_active:
            messagebox.showwarning(self.tr("busy_title"), self.tr("busy_msg"))
            return

        sec = self.sector_var.get().strip()
        lim = self.limit_var.get().strip()
        self.autohunt_active = True
        self.stop_flag = False
        self.autohunt_btn.config(state="disabled", text=self.tr("btn_autohunt_run"))
        self.log(self.tr("autohunt_start").format(sec=sec, lim=lim))

        def step2():
            self.run_script("recheck_all.py", ["--only-new"], on_done=step3)

        def step3():
            deep_args = self._get_valid_deep_check_args(tic=None, only_new=True)
            self.run_script("deep_check.py", deep_args, on_done=step4)

        def step4():
            if self._resolve_script("centroid_check.py"):
                self.run_script("centroid_check.py", ["--only-new"], on_done=step5)
            else:
                step5()

        def step5():
            def done_all():
                self.log(self.tr("autohunt_done"))
                self._finish_autohunt()
                self.open_html_report()

            self.run_script("make_html.py", on_done=done_all)

        self.run_script("tic_blind_search.py", ["--sector", sec, "--limit", lim], on_done=step2)

    def run_sector_autopilot(self):
        self.run_full_autohunt()

    def run_single_tic_full(self):
        tic = self.tic_var.get().strip().replace("TIC", "").strip()
        if not tic.isdigit():
            messagebox.showwarning("TIC ID", self.tr("err_no_tic"))
            return

        def step2():
            self.run_script("recheck_all.py", ["--tic", tic], on_done=step3)

        def step3():
            self.run_script("deep_check.py", ["--tic", tic], on_done=step4)

        def step4():
            if self._resolve_script("centroid_check.py"):
                self.run_script("centroid_check.py", ["--tic", tic], on_done=step5)
            else:
                step5()

        def step5():
            self.run_script("make_html.py", on_done=self.open_html_report)

        self.run_script("tic_blind_search.py", ["--tic", tic], on_done=step2)

    def run_deep_and_centroid(self):
        tic = self.tic_var.get().strip().replace("TIC", "").strip()
        args = ["--tic", tic] if tic.isdigit() else ["--input", "results/rechecked_candidates.csv"]
        cent_args = ["--tic", tic] if tic.isdigit() else []

        def step2():
            if self._resolve_script("centroid_check.py"):
                self.run_script("centroid_check.py", cent_args, on_done=step3)
            else:
                step3()

        def step3():
            self.run_script("make_html.py", on_done=self.open_html_report)

        self.run_script("deep_check.py", args, on_done=step2)

    def run_build_and_open_html(self):
        self.run_script("make_html.py", on_done=self.open_html_report)

    def open_html_report(self):
        root_html = os.path.join(BASE_DIR, "EXOAI_HUNTER_v4_Report.html")
        root_res_html = os.path.join(BASE_DIR, "results", "EXOAI_HUNTER_v4_Report.html")
        bundle_html = os.path.join(BUNDLE_DIR, "EXOAI_HUNTER_v4_Report.html")
        bundle_res_html = os.path.join(BUNDLE_DIR, "results", "EXOAI_HUNTER_v4_Report.html")

        for src_cand in (bundle_html, bundle_res_html):
            if os.path.exists(src_cand) and os.path.abspath(src_cand) != os.path.abspath(root_html):
                need_copy = not os.path.exists(root_html)
                if not need_copy:
                    try:
                        need_copy = os.path.getmtime(src_cand) > os.path.getmtime(root_html)
                    except OSError:
                        need_copy = False
                if need_copy:
                    try:
                        shutil.copy2(src_cand, root_html)
                    except OSError:
                        pass
                break

        candidates = [
            root_html,
            root_res_html,
            bundle_html,
            bundle_res_html,
        ]
        for path in candidates:
            if os.path.exists(path):
                uri = Path(os.path.abspath(path)).as_uri()
                webbrowser.open(uri)
                self.log(self.tr("html_opened").format(path=os.path.abspath(path)))
                return
        messagebox.showinfo("HTML", self.tr("err_no_html"))

    def run_train_v4(self):
        def after_train():
            self.log(self.tr("auto_clean_train"))
            enforce_cache_limit(MAX_CACHE_GB, wipe_all=True, log_cb=self.log, lang=self.lang)
            self.after(0, self.update_cache_label)

        script = "train_v4.py" if self._resolve_script("train_v4.py") else "train_v3.py"
        self.run_script(script, on_done=after_train)

    def stop_process(self):
        self.stop_flag = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.log(self.tr("stop_msg"))
        self.prog_lbl.config(text=self.tr("prog_idle"), fg="#94a3b8")
        if self.autohunt_active:
            self._finish_autohunt()


if __name__ == "__main__":
    app = ExoAIHunterGUI()
    app.mainloop()
