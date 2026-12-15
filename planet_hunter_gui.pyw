import os
import sys
import json
import subprocess
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk, messagebox

# ==============================================================================
#  INTERNAL WORKER DISPATCHER FOR PYINSTALLER (.EXE)
# ==============================================================================
if "--run-worker" in sys.argv:
    idx = sys.argv.index("--run-worker")
    script_name = sys.argv[idx + 1]
    worker_args = sys.argv[idx + 2:]
    bundle_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    target_script = os.path.join(bundle_dir, script_name)
    if not os.path.exists(target_script):
        target_script = os.path.join(os.getcwd(), script_name)
    sys.argv = [target_script] + worker_args
    with open(target_script, "r", encoding="utf-8") as f:
        code = compile(f.read(), target_script, "exec")
    exec(code, {"__name__": "__main__", "__file__": target_script})
    sys.exit(0)

# ==============================================================================
#  MAIN GUI APPLICATION (BILINGUAL EN / RU)
# ==============================================================================
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
    BUNDLE_DIR = getattr(sys, "_MEIPASS", BASE_DIR)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    BUNDLE_DIR = BASE_DIR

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
        "title": "EXOAI HUNTER v4.0.0 — RTX 3060 / TransitNet v4 (91.3%)",
        "header": "EXOAI HUNTER v4.0.0 | TransitNet v4 (91.3%)",
        "cache_calc": "Cache: calculating...",
        "cache_fmt": "FITS/TPF Cache: {gb:.2f} / {lim:.1f} GB",
        "sector_lbl": "TESS Sector:",
        "limit_lbl": "Star Limit:",
        "tic_lbl": "TIC ID (Single Check):",
        "btn_autopilot": "1. Sector Autopilot (New)",
        "btn_single_tic": "2. Full Check 1 TIC (From Scratch)",
        "btn_deep_cent": "3. Deep Check + Centroid (TIC)",
        "btn_13bases": "4. Cross-Check 13 Catalogs (All)",
        "btn_html": "5. Build HTML Report (13 Bases)",
        "btn_train": "6. Fine-Tune AI (TransitNet v4)",
        "btn_open_html": "Open HTML Report",
        "btn_clean_cache": "Clear Cache (<2 GB)",
        "btn_stop": "STOP",
        "lang_btn": "Language: EN (Switch to RU)",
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
    },
    "RU": {
        "title": "EXOAI HUNTER v4.0.0 — RTX 3060 / TransitNet v4 (91.3%)",
        "header": "EXOAI HUNTER v4.0.0 | TransitNet v4 (91.3%)",
        "cache_calc": "Кэш: расчёт...",
        "cache_fmt": "Кэш FITS/TPF: {gb:.2f} / {lim:.1f} ГБ",
        "sector_lbl": "Сектор TESS:",
        "limit_lbl": "Лимит звёзд:",
        "tic_lbl": "TIC ID (для одиночной проверки):",
        "btn_autopilot": "1. Автопилот сектора (новые)",
        "btn_single_tic": "2. Проверить 1 TIC с нуля (полный)",
        "btn_deep_cent": "3. Deep Check + Центроид (TIC)",
        "btn_13bases": "4. Сверка 13 баз (вся база)",
        "btn_html": "5. Собрать HTML (13 баз)",
        "btn_train": "6. Дообучить ИИ (TransitNet v4)",
        "btn_open_html": "Открыть HTML-отчёт",
        "btn_clean_cache": "Очистить кэш (<2 ГБ)",
        "btn_stop": "СТОП",
        "lang_btn": "Язык: RU (Переключить на EN)",
        "busy_title": "Занято",
        "busy_msg": "Дождитесь завершения текущего процесса или нажмите СТОП.",
        "err_not_found": "[ОШИБКА] Скрипт не найден: {path}\n",
        "err_no_tic": "Введите числовой номер TIC ID.",
        "err_no_html": "Файл отчёта ещё не создан. Нажмите '5. Собрать HTML (13 баз)'.",
        "stop_msg": "\n[СТОП] Процесс принудительно остановлен.\n",
        "cache_clean_msg": "[CACHE] {mode}: освобождено {freed:.1f} МБ | остаток кэша: {rem:.1f} МБ\n",
        "mode_wipe": "Полная очистка",
        "mode_limit": "Лимит {lim:.1f} ГБ",
        "auto_clean_train": "[AUTO-CLEAN] Дообучение TransitNet v4 завершено. Полная очистка кэша...\n",
        "html_opened": "[HTML] Открываю в браузере: {path}\n",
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
    return "EN"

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

def enforce_cache_limit(limit_gb=MAX_CACHE_GB, wipe_all=False, log_cb=None, lang="EN"):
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

class ExoAIHunterGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.lang = load_lang()
        self.geometry("1040x710")
        self.configure(bg="#0f172a")
        self.proc = None
        self._build_ui()
        self.apply_language()
        self.after(400, self._check_cache_on_start)

    def tr(self, key):
        return I18N[self.lang][key]

    def _build_ui(self):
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
        self.lang_btn.pack(side="left", padx=(0, 14))

        self.cache_lbl = tk.Label(right_hdr, font=("Segoe UI", 10, "bold"), fg="#a7f3d0", bg="#1e293b")
        self.cache_lbl.pack(side="left")

        ctrl = tk.Frame(self, bg="#0f172a", pady=10, padx=15)
        ctrl.pack(fill="x")

        self.sector_lbl = tk.Label(ctrl, fg="#e2e8f0", bg="#0f172a", font=("Segoe UI", 10))
        self.sector_lbl.grid(row=0, column=0, padx=5)
        self.sector_var = tk.StringVar(value="85")
        tk.Entry(ctrl, textvariable=self.sector_var, width=8, font=("Segoe UI", 10)).grid(row=0, column=1, padx=5)

        self.limit_lbl = tk.Label(ctrl, fg="#e2e8f0", bg="#0f172a", font=("Segoe UI", 10))
        self.limit_lbl.grid(row=0, column=2, padx=5)
        self.limit_var = tk.StringVar(value="10")
        tk.Entry(ctrl, textvariable=self.limit_var, width=8, font=("Segoe UI", 10)).grid(row=0, column=3, padx=5)

        self.tic_lbl = tk.Label(ctrl, fg="#e2e8f0", bg="#0f172a", font=("Segoe UI", 10))
        self.tic_lbl.grid(row=0, column=4, padx=5)
        self.tic_var = tk.StringVar(value="459969365")
        tk.Entry(ctrl, textvariable=self.tic_var, width=14, font=("Segoe UI", 10)).grid(row=0, column=5, padx=5)

        btns = tk.Frame(self, bg="#0f172a", padx=15, pady=5)
        btns.pack(fill="x")

        self.btn_widgets = {}
        specs = [
            ("btn_autopilot", "#0284c7", self.run_sector_autopilot, 0, 0),
            ("btn_single_tic", "#2563eb", self.run_single_tic_full, 0, 1),
            ("btn_deep_cent", "#7c3aed", self.run_deep_and_centroid, 0, 2),
            ("btn_13bases", "#1d4ed8", lambda: self.run_script("recheck_all.py"), 1, 0),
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
                command=cmd,
            )
            b.grid(row=r, column=c, padx=5, pady=4, sticky="ew")
            self.btn_widgets[key] = b

        for c in range(3):
            btns.columnconfigure(c, weight=1)

        log_frame = tk.Frame(self, bg="#0f172a", padx=15, pady=8)
        log_frame.pack(fill="both", expand=True)

        self.log_box = tk.Text(
            log_frame,
            bg="#020617",
            fg="#e2e8f0",
            insertbackground="white",
            font=("Consolas", 10),
            wrap="word",
            relief="flat",
        )
        sb = tk.Scrollbar(log_frame, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_box.pack(side="left", fill="both", expand=True)

        self.log_box.tag_configure("green", foreground="#34d399")
        self.log_box.tag_configure("blue", foreground="#38bdf8")
        self.log_box.tag_configure("yellow", foreground="#fbbf24")
        self.log_box.tag_configure("red", foreground="#f87171")
        self.log_box.tag_configure("default", foreground="#e2e8f0")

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
        for key, btn in self.btn_widgets.items():
            btn.config(text=self.tr(key))
        self.update_cache_label()

    def _detect_tag(self, line):
        up = line.upper()
        if any(k in up for k in ["КАНДИДАТ", "CANDIDATE!", "ON-TARGET", "NEW-13", "SUCCESS", "ГОТОВО", "ЗАВЕРШЕНО"]):
            return "green"
        if any(k in up for k in ["[ОШИБКА]", "[ERROR]", "[СБОЙ]", "OFF-TARGET", "[СТОП]", "[STOP]", "CONTAMINATED"]):
            return "red"
        if any(k in up for k in ["[CACHE]", "[AUTO-CLEAN]", "WARNING", "ПРЕДУПРЕЖДЕНИЕ"]):
            return "yellow"
        if any(k in up for k in [">>>", "<<<", "[ЭТАП", "[STEP", "[CENTROID]", "[DEEPCHECK]", "[HTML]"]):
            return "blue"
        return "default"

    def log(self, text):
        self.after(0, self._append_log, text)

    def _append_log(self, text):
        for line in text.splitlines(keepends=True):
            tag = self._detect_tag(line)
            self.log_box.insert("end", line, tag)
        self.log_box.see("end")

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

    def run_script(self, script_name, args=None, on_done=None):
        if self.proc and self.proc.poll() is None:
            messagebox.showwarning(self.tr("busy_title"), self.tr("busy_msg"))
            return

        script_path = self._resolve_script(script_name)
        if not script_path:
            self.log(self.tr("err_not_found").format(path=script_name))
            return

        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--run-worker", script_name] + (args or [])
        else:
            cmd = [sys.executable, "-u", script_path] + (args or [])

        self.log(f"\n>>> RUN: {' '.join(cmd)}\n")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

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
                enforce_cache_limit(MAX_CACHE_GB, wipe_all=False, log_cb=self.log, lang=self.lang)
                self.after(0, self.update_cache_label)
                if on_done and rc == 0:
                    on_done()
            except Exception as e:
                self.log(f"[ERROR] {e}\n")

        threading.Thread(target=worker, daemon=True).start()

    def run_sector_autopilot(self):
        sec = self.sector_var.get().strip()
        lim = self.limit_var.get().strip()

        def step2():
            self.run_script("recheck_all.py", ["--only-new"], on_done=step3)

        def step3():
            self.run_script("deep_check.py", ["--only-new"], on_done=step4)

        def step4():
            self.run_script("centroid_check.py", ["--only-new"], on_done=step5)

        def step5():
            self.run_script("make_html.py", on_done=self.open_html_report)

        self.run_script("tic_blind_search.py", ["--sector", sec, "--limit", lim], on_done=step2)

    def run_single_tic_full(self):
        tic = self.tic_var.get().strip().replace("TIC", "").strip()
        if not tic.isdigit():
            messagebox.showwarning("TIC ID", self.tr("err_no_tic"))
            return

        def step2():
            self.run_script("recheck_all.py", ["--only-new"], on_done=step3)

        def step3():
            self.run_script("deep_check.py", ["--tic", tic], on_done=step4)

        def step4():
            self.run_script("centroid_check.py", ["--tic", tic], on_done=step5)

        def step5():
            self.run_script("make_html.py", on_done=self.open_html_report)

        self.run_script("tic_blind_search.py", ["--tic", tic], on_done=step2)

    def run_deep_and_centroid(self):
        tic = self.tic_var.get().strip().replace("TIC", "").strip()
        args = ["--tic", tic] if tic else []

        def step2():
            self.run_script("centroid_check.py", args, on_done=step3)

        def step3():
            self.run_script("make_html.py", on_done=self.open_html_report)

        self.run_script("deep_check.py", args, on_done=step2)

    def run_build_and_open_html(self):
        self.run_script("make_html.py", on_done=self.open_html_report)

    def open_html_report(self):
        for path in [
            os.path.join(BASE_DIR, "EXOAI_HUNTER_v4_Report.html"),
            os.path.join(BASE_DIR, "results", "EXOAI_HUNTER_v4_Report.html"),
        ]:
            if os.path.exists(path):
                webbrowser.open(f"file:///{path.replace(os.sep, '/')}")
                self.log(self.tr("html_opened").format(path=path))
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
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.log(self.tr("stop_msg"))

if __name__ == "__main__":
    app = ExoAIHunterGUI()
    app.mainloop()
