#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (ОПЕРАЦИЯ Ы) — Spatial Glass Cockpit
Проверенная финальная версия:
  + Неблокирующий буферизованный поток логов ЦУП (Buffered Log Batcher 80 мс) — нулевые фризы GUI при шквале строк от GPU
  + Живая синхронизация заряда 3D-мозга ИИ (window._exoSetBrainFill) с базой Active Learning каждые 5 сек
  + Живой бейдж здоровья конвейера в шапке: счётчик записей SQLite WAL (включая wal_cache, eternal_cache, branch_shared_cache)
  + Жёсткое завершение дерева дочерних процессов при нажатии ■ СТОП (taskkill /F /T на Windows без зависших воркеров)
  + Полная стыковка Автопилота 01 -> 06 с флагами --only-new на уровнях L2..L6
"""

import os
import sys
import sqlite3
import subprocess
import threading
import re
from pathlib import Path
from nicegui import ui, app

from hunter_3d import build_hologram_scene
from hunter_data import LAYERS, ROADMAP
from hunter_runner import CORE_DIR, get_hw_summary, get_al_progress, voice_stub_check, build_cmd

BASE_COCKPIT_DIR = Path(__file__).resolve().parent
ATLAS_FILE = BASE_COCKPIT_DIR / "EXOAI_HUNTER_V5_Library_v4.html"
if ATLAS_FILE.exists():
    app.add_static_files("/atlas", str(BASE_COCKPIT_DIR))

UNIFIED_RESULTS_DIR = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
WAL_DB_PATH = UNIFIED_RESULTS_DIR / "exoai_eternal_wal_cache.sqlite"

CSS = """
body {
    background: radial-gradient(circle at 50% 20%, #0b1933 0%, #030712 75%);
    color: #e2e8f0;
    font-family: 'Segoe UI', sans-serif;
}
.glass-card {
    background: linear-gradient(145deg, rgba(11, 22, 44, 0.86), rgba(5, 11, 24, 0.94));
    border: 1px solid rgba(56, 189, 248, 0.34);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.10);
    clip-path: polygon(12px 0, 100% 0, 100% calc(100% - 12px), calc(100% - 12px) 100%, 0 100%, 0 12px);
}
.glass-gold {
    border-color: rgba(251, 191, 36, 0.45);
}
.sec-box {
    background: rgba(6, 13, 28, 0.55);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 8px;
    padding: 7px 9px;
}

.q-btn {
    border-radius: 9px !important;
    background: linear-gradient(180deg, rgba(22, 42, 78, 0.62) 0%, rgba(8, 16, 32, 0.94) 100%) !important;
    box-shadow: 0 3px 0 rgba(2, 6, 18, 0.92), inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
    font-weight: 500 !important;
    transition: transform 0.12s ease, filter 0.14s ease !important;
}
.q-btn:hover {
    transform: translateY(-1px) !important;
    filter: brightness(1.08) !important;
}
.q-btn:active {
    transform: translateY(2px) !important;
}

.q-btn.btn-auto-clean {
    background: linear-gradient(180deg, #d97706 0%, #b45309 100%) !important;
    border: 1px solid rgba(251, 191, 36, 0.55) !important;
    color: #fffbeb !important;
    font-weight: 600 !important;
    box-shadow: 0 3px 0 rgba(2, 6, 18, 0.92), inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
}

.q-btn.btn-stop-ruby {
    background: linear-gradient(180deg, #dc2626 0%, #991b1b 100%) !important;
    border: 1px solid rgba(248, 113, 113, 0.55) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 3px 0 rgba(2, 6, 18, 0.92), inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
}

.layer-chip-btn {
    min-height: 30px !important;
    height: 30px !important;
    padding: 0 6px !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

.tsup-log, .tsup-log div, .tsup-log span, .tsup-log p {
    white-space: pre-wrap !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
    max-width: 100% !important;
    font-weight: 400 !important;
    line-height: 1.38 !important;
}
"""

ZONE_OPTIONS = {
    "0": "Зона: Весь сектор",
    "1": "Зона 1/4 (Эклиптика)",
    "2": "Зона 2/4 (Средняя-Юг)",
    "3": "Зона 3/4 (Средняя-Север)",
    "4": "Зона 4/4 (Полюс CVZ)",
}

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _get_wal_live_badge() -> str:
    """Читает количество записей в едином SQLite WAL без блокировки базы."""
    try:
        if not WAL_DB_PATH.exists():
            return "WAL: init"
        with sqlite3.connect(f"file:{WAL_DB_PATH}?mode=ro", uri=True, timeout=1.0) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            n_cache = 0
            for tbl in ("wal_cache", "eternal_cache", "branch_shared_cache"):
                if tbl in tables:
                    n_cache += int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] or 0)
            n_reg = 0
            if "pipeline_master_state" in tables:
                n_reg = int(conn.execute("SELECT COUNT(*) FROM pipeline_master_state").fetchone()[0] or 0)
            return f"WAL: {n_cache} кэш | {n_reg} реестр"
    except Exception:
        return "WAL: активен"


def _kill_process_tree(proc):
    """Корректно завершает процесс и все его дочерние потоки/воркеры рендера."""
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
                timeout=3.0,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


@ui.page("/")
def main_page():
    ui.add_head_html("<style>" + CSS + "</style>")
    cur_lang = ["ru"]

    with ui.dialog() as dlg_book, ui.card().classes("glass-card w-[760px] max-w-[92vw] text-slate-200"):
        b_head = ui.label().classes("text-lg font-bold text-cyan-300")
        b_sub = ui.label().classes("text-xs text-slate-400 mb-2")
        with ui.tabs().classes("w-full") as tabs:
            t1 = ui.tab("1. СУТЬ И СРАВНЕНИЕ")
            t2 = ui.tab("2. ФИЗИКА И ФОРМУЛЫ")
            t3 = ui.tab("3. СТАТЬИ arXiv")
        with ui.tab_panels(tabs, value=t1).classes("w-full bg-transparent"):
            with ui.tab_panel(t1):
                with ui.row().classes("w-full gap-3"):
                    b_std = ui.label().classes("flex-1 p-3 rounded bg-slate-900/80 border-l-4 border-slate-400 text-xs")
                    b_sys = ui.label().classes("flex-1 p-3 rounded bg-slate-900/80 border-l-4 border-cyan-400 text-xs")
            with ui.tab_panel(t2):
                b_mth = ui.label().classes("p-3 rounded bg-slate-950 font-mono text-amber-300 text-sm")
            with ui.tab_panel(t3):
                b_ref = ui.column().classes("gap-2 w-full")
        ui.button("ЗАКРЫТЬ", on_click=dlg_book.close).props("flat color=red")

    def open_layer(L):
        b_head.text = "СЛОЙ " + str(L.get("n", "")) + " • " + str(L.get("s", ""))
        b_sub.text = str(L.get("sub", ""))
        b_std.text = "СТАНДАРТНЫЙ ПОДХОД: " + str(L.get("std", ""))
        b_sys.text = "В EXOAI HUNTER: " + str(L.get("sys", ""))
        b_mth.text = str(L.get("m", ""))
        b_ref.clear()
        with b_ref:
            for title, url in L.get("refs", []):
                ui.link("🔗 " + title, url, new_tab=True).classes("text-cyan-300 underline text-sm")
        dlg_book.open()

    with ui.dialog() as dlg_rm, ui.card().classes("glass-card glass-gold w-[740px] max-w-[92vw] text-slate-200"):
        ui.label("ДОРОЖНАЯ КАРТА EXOAI HUNTER (ОПЕРАЦИЯ Ы • v5.0)").classes("text-base font-bold text-amber-300")
        for st, col, ttl, desc in ROADMAP:
            with ui.card().classes("w-full bg-slate-900/80 p-2 border-l-4").style("border-color:" + col):
                ui.label("[" + str(st) + "] " + str(ttl)).style("color:" + col + ";font-weight:600;font-size:12px")
                ui.label(str(desc)).classes("text-xs text-slate-300")
        ui.button("ЗАКРЫТЬ", on_click=dlg_rm.close).props("flat color=red")

    def open_atlas():
        if ATLAS_FILE.exists():
            ui.navigate.to(f"/atlas/EXOAI_HUNTER_V5_Library_v4.html?lang={cur_lang[0]}", new_tab=True)
        else:
            ui.notify("Файл EXOAI_HUNTER_V5_Library_v4.html не найден рядом с кокпитом!", color="warning")

    def on_lang_change(e):
        val = str(e.value)
        if "EN" in val:
            cur_lang[0] = "en"
        elif "ZH" in val:
            cur_lang[0] = "zh"
        elif "AR" in val:
            cur_lang[0] = "ar"
        else:
            cur_lang[0] = "ru"
        ui.notify("Язык интерфейса: " + val)

    def on_eco_toggle(e):
        is_eco = bool(e.value)
        ui.run_javascript(
            "if(window._exoSetEcoMode){window._exoSetEcoMode(" + ("true" if is_eco else "false") + ");}"
        )
        ui.notify("Режим ECO: " + ("ВКЛ (3D-мозг приглушён)" if is_eco else "ВЫКЛ (3D-мозг активен)"))

    with ui.row().classes("w-full items-center justify-between px-4 py-2 glass-card"):
        ui.label("✦ EXOAI HUNTER v5.0 // СТЕКЛЯННЫЙ ПУЛЬТ (ЯДРО: ОПЕРАЦИЯ Ы)").classes("text-sm font-bold text-cyan-300")
        with ui.row().classes("items-center gap-3"):
            hw_lbl = ui.label(get_hw_summary()).classes("text-xs text-emerald-300 font-mono")
            wal_lbl = ui.label(_get_wal_live_badge()).classes("text-xs text-cyan-300 font-mono px-2 py-0.5 rounded bg-slate-900/80 border border-cyan-500/30")
        ui.timer(3.0, lambda: hw_lbl.set_text(get_hw_summary()))
        ui.timer(4.5, lambda: wal_lbl.set_text(_get_wal_live_badge()))
        with ui.row().classes("items-center gap-2"):
            ui.select(["🌐 RU", "🌐 EN", "🌐 ZH", "🌐 AR"], value="🌐 RU", on_change=on_lang_change).props("dark dense outlined")
            ui.switch("🌿 ECO", value=False, on_change=on_eco_toggle).props("dark color=green dense")
            ui.button("📚 БИБЛИОТЕКА", on_click=open_atlas).props("outline color=cyan size=sm")
            ui.button("📋 ЖУРНАЛ", on_click=dlg_rm.open).props("outline color=amber size=sm")
            ui.button("🎙️ ГОЛОС [RU / v5.1]", on_click=lambda: ui.notify(voice_stub_check("Проверка русского голосового буфера"))).props("outline color=purple size=sm")

    with ui.row().classes("w-full gap-3 px-3 py-2 no-wrap items-stretch"):
        with ui.card().classes("glass-card w-[330px] shrink-0 p-2.5 gap-2 text-slate-200"):

            with ui.column().classes("w-full sec-box gap-1.5"):
                ui.label("1. ПАРАМЕТРЫ ЦЕЛИ И ФИЛЬТРЫ").classes("text-[10px] font-semibold text-amber-300 tracking-wider")
                tic = ui.input("TIC (пусто = вся очередь)").props("dark dense outlined").classes("w-full")
                with ui.row().classes("w-full gap-1.5 no-wrap"):
                    sec = ui.input("Сектор", value="97").props("dark dense outlined").classes("flex-1")
                    lim = ui.input("Лимит", value="50").props("dark dense outlined").classes("flex-1")
                zone_sel = ui.select(
                    ZONE_OPTIONS,
                    value="0",
                    on_change=lambda e: ui.notify("Участок сектора: " + ZONE_OPTIONS.get(str(e.value), "")),
                ).props("dark dense outlined").classes("w-full")
                with ui.row().classes("w-full gap-1 items-center justify-between"):
                    mdwarf_sw = ui.switch("🔴 M-DWARF", value=False, on_change=lambda e: ui.notify("Красные карлики: " + ("ВКЛ" if e.value else "ВЫКЛ"))).props("dark color=red dense")
                    lift_sw = ui.switch("🚀 ЛИФТ Pre-L1", value=True, on_change=lambda e: ui.notify("Умный лифт Pre-L1: " + ("ВКЛ" if e.value else "ВЫКЛ"))).props("dark color=cyan dense")
                butter_sw = ui.switch("🧈 МАСЛО (Без TOI / <100 пк / 12–60d)", value=False, on_change=lambda e: ui.notify("Режим МАСЛО: " + ("ВКЛ" if e.value else "ВЫКЛ"))).props("dark color=amber dense")

            log_box = []
            tsup_status_lbl = []
            tsup_progress = []
            active_proc = [None]
            is_busy = [False]
            brain_stage = ["idle"]

            log_buf_lock = threading.Lock()
            pending_logs = []
            pending_status = [None]
            pending_prog = [None]

            def set_brain_stage(st):
                brain_stage[0] = st

            ui.timer(0.4, lambda: ui.run_javascript(f"if(window._exoSetActiveStage)window._exoSetActiveStage('{brain_stage[0]}')"))

            def ru_log(s):
                for a, b in [
                    ("Downloading", "Скачивание"),
                    ("Searching", "Поиск"),
                    ("Running BLS", "Расчёт GPU BLS"),
                    ("Sector", "Сектор"),
                    ("Target", "Цель"),
                    ("Candidate", "Кандидат"),
                    ("Score", "Рейтинг"),
                    ("Saved", "Сохранено"),
                    ("Error", "Ошибка"),
                    ("Finished", "Завершено"),
                ]:
                    s = s.replace(a, b)
                return s

            def _classify_log_color(line: str) -> str:
                up = line.upper()
                if any(k in up for k in ("[КАНДИДАТ!]", "[HIT", "GOLD", "ACTIVE-LEARNING", "SCORE", "ON-TARGET", "VALIDATED_CTOI", "EXOVEIL", "M-DWARF", "L6-CTOI", "МАСЛО", "BUTTER", "FPP=")):
                    return "text-amber-300"
                if any(k in up for k in ("ОШИБКА", "ERROR", "[СТОП]", "OFF-TARGET", "FAIL", "EXCEPTION", "VETO", "TIMEOUT-SKIP", "REJECT")):
                    return "text-rose-400"
                if any(k in up for k in ("$ [CWD", "$ ", "GPU-BLS", "[SCOUT", "[ONLINE]", "[ENGINE]", "[ГОТОВО]", "TRIAGE", "ЛИФТ", "АВТОПИЛОТ", "WATCHDOG", "PREFETCH", "CALIB", "[КЭШ]")):
                    return "text-cyan-300"
                if any(k in up for k in ("[ЧИСТО]", "ПРОПУСК", "ОТСЕЯНО", "[SKIP]", "[OFFLINE]", "EARLY-EXIT")):
                    return "text-slate-400"
                return "text-emerald-300"

            def push_colored_log(line: str):
                up = line.upper()
                with log_buf_lock:
                    if "PROGRESS:" in up:
                        m_pct = re.search(r"PROGRESS:\s*(\d+)%", up)
                        if m_pct:
                            pending_prog[0] = max(0.0, min(1.0, int(m_pct.group(1)) / 100.0))
                        parts = line.split("|", 1)
                        if len(parts) > 1:
                            pending_status[0] = parts[1].strip()
                    elif any(tag in up for tag in ("[L1", "[L2", "[L3", "[L4", "[L5", "[L6", "[SHIFT-STACK]", "[FLARE")):
                        pending_status[0] = line[:95]

                    pending_logs.append((line, _classify_log_color(line)))
                    if len(pending_logs) > 400:
                        del pending_logs[:-400]

            def _flush_log_batch():
                if not log_box:
                    return
                with log_buf_lock:
                    if not pending_logs and pending_status[0] is None and pending_prog[0] is None:
                        return
                    batch = list(pending_logs)
                    pending_logs.clear()
                    st_txt = pending_status[0]
                    pending_status[0] = None
                    pr_val = pending_prog[0]
                    pending_prog[0] = None

                if pr_val is not None and tsup_progress:
                    tsup_progress[0].set_value(pr_val)
                if st_txt is not None and tsup_status_lbl:
                    tsup_status_lbl[0].set_text(st_txt)
                lg = log_box[0]
                for ln_txt, cls_col in batch:
                    lg.push(ln_txt, classes=cls_col)

            ui.timer(0.08, _flush_log_batch)

            def _scan_flags():
                fl = []
                z_val = str(zone_sel.value or "0")
                if z_val in ("1", "2", "3", "4"):
                    fl.extend(["--zone", z_val])
                if lift_sw.value:
                    fl.append("--smart-lift")
                if butter_sw.value:
                    fl.append("--butter")
                if mdwarf_sw.value:
                    fl.append("--mdwarf")
                return fl

            def _guard_busy() -> bool:
                if is_busy[0] or (active_proc[0] is not None and active_proc[0].poll() is None):
                    ui.notify("Конвейер уже работает — дождитесь завершения или нажмите ■ СТОП!", color="warning")
                    return True
                return False

            def run_cache_maintenance():
                if _guard_busy():
                    return
                is_busy[0] = True
                set_brain_stage("hub")
                with log_buf_lock:
                    pending_status[0] = "Санитарная очистка и проверка кэша WAL..."
                push_colored_log("★ [КЭШ] Запуск проверки двухуровневого кэша (RAM LRU + SQLite WAL)...")

                def _wk_cache():
                    try:
                        c_dir = str(CORE_DIR)
                        if c_dir not in sys.path:
                            sys.path.insert(0, c_dir)
                        from cache_manager import CacheManager
                        cm = CacheManager(CORE_DIR, "astro_cosmos")
                        removed = cm.prune_expired()
                        st = cm.stats()
                        push_colored_log(f"[КЭШ] Очищено просроченных записей: {removed} | Статистика: {st}")
                        with log_buf_lock:
                            pending_prog[0] = 1.0
                            pending_status[0] = f"Кэш проверен (удалено: {removed})"
                    except Exception as exc:
                        push_colored_log(f"[ОШИБКА] Ошибка обслуживания кэша: {exc}")
                    finally:
                        is_busy[0] = False
                        set_brain_stage("idle")

                threading.Thread(target=_wk_cache, daemon=True).start()

            def run_mod(rel, args=None, pass_tic=False, pass_sector=False, stage_id="idle"):
                if _guard_busy():
                    return
                final_args = list(args) if args else []
                t_digits = re.sub(r"\D", "", str(tic.value or ""))
                s_digits = re.sub(r"\D", "", str(sec.value or "")) or "97"
                l_digits = re.sub(r"\D", "", str(lim.value or "")) or "50"
                if pass_sector:
                    final_args.extend(["--sector", s_digits, "--limit", l_digits])
                if pass_tic and t_digits:
                    final_args.extend(["--tic", t_digits])
                if "tic_blind_search.py" in rel:
                    for f_item in _scan_flags():
                        if f_item not in final_args:
                            final_args.append(f_item)
                elif mdwarf_sw.value and ("autopilot.py" in rel or "flare_hunter.py" in rel):
                    if "--mdwarf" not in final_args:
                        final_args.append("--mdwarf")

                cmd = build_cmd(rel, final_args)
                is_busy[0] = True
                set_brain_stage(stage_id)
                with log_buf_lock:
                    pending_prog[0] = 0.05
                    pending_status[0] = f"Запуск: {rel}"
                push_colored_log("$ [CWD: " + str(CORE_DIR) + "] " + " ".join(cmd))

                def _wk():
                    try:
                        pr = subprocess.Popen(
                            cmd,
                            cwd=str(CORE_DIR),
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            creationflags=CREATE_NO_WINDOW,
                        )
                        active_proc[0] = pr
                        for ln in pr.stdout:
                            push_colored_log(ru_log(ln.rstrip()))
                        rc = pr.wait()
                        with log_buf_lock:
                            pending_prog[0] = 1.0
                            pending_status[0] = f"Завершено (код {rc})"
                        push_colored_log("[ГОТОВО] Код: " + str(rc))
                    except Exception as exc:
                        push_colored_log("[ОШИБКА] Сбой запуска: " + str(exc))
                    finally:
                        active_proc[0] = None
                        is_busy[0] = False
                        set_brain_stage("idle")

                threading.Thread(target=_wk, daemon=True).start()

            def run_autopilot():
                if _guard_busy():
                    return
                t_digits = re.sub(r"\D", "", str(tic.value or ""))
                s_digits = re.sub(r"\D", "", str(sec.value or "")) or "97"
                l_digits = re.sub(r"\D", "", str(lim.value or "")) or "50"
                l1_flags = _scan_flags()
                is_busy[0] = True
                with log_buf_lock:
                    pending_prog[0] = 0.02

                def _auto_chain():
                    steps = [
                        ("01/06 • L1 Секторный поиск TESS", "branches/astro_cosmos/tic_blind_search.py", (["--tic", t_digits] if t_digits else ["--sector", s_digits, "--limit", l_digits]) + l1_flags, "bls"),
                        ("02/06 • L2 Кросс-чек 18 баз + Радио", "branches/astro_cosmos/recheck_all.py", (["--tic", t_digits] if t_digits else ["--only-new"]), "hub"),
                        ("03/06 • L3 Deep Check + Физика", "branches/astro_cosmos/deep_check.py", (["--tic", t_digits] if t_digits else ["--only-new"]), "phys"),
                        ("04/06 • L4 Центроид TPF + DSS2", "branches/astro_cosmos/centroid_check.py", (["--tic", t_digits] if t_digits else ["--only-new"]), "tpf"),
                        ("05/06 • L5 Gold MCMC (R-hat < 1.01)", "branches/astro_cosmos/gold_mcmc_fitter.py", (["--tic", t_digits] if t_digits else ["--only-new"]), "mcmc"),
                        ("06/06 • L6 СПЕКЛ / ПАКЕТ CTOI", "branches/astro_cosmos/16_cross_ctoi.py", (["--tic", t_digits] if t_digits else ["--only-new"]), "mcmc"),
                    ]
                    try:
                        for idx_st, (title_st, rel_p, st_args, st_id) in enumerate(steps):
                            if not is_busy[0]:
                                break
                            set_brain_stage(st_id)
                            with log_buf_lock:
                                pending_prog[0] = round(idx_st / len(steps), 2)
                                pending_status[0] = f"АВТОПИЛОТ: {title_st}"
                            cmd = build_cmd(rel_p, st_args)
                            push_colored_log(f"★ [АВТОПИЛОТ] {title_st}")
                            push_colored_log("$ " + " ".join(cmd))
                            pr = subprocess.Popen(
                                cmd,
                                cwd=str(CORE_DIR),
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                creationflags=CREATE_NO_WINDOW,
                            )
                            active_proc[0] = pr
                            for ln in pr.stdout:
                                push_colored_log(ru_log(ln.rstrip()))
                            rc = pr.wait()
                            if rc != 0:
                                push_colored_log(f"[СТОП] Автопилот прерван на этапе {title_st} (код {rc})")
                                with log_buf_lock:
                                    pending_status[0] = f"Прервано на {title_st}"
                                break
                        else:
                            with log_buf_lock:
                                pending_prog[0] = 1.0
                                pending_status[0] = "АВТОПИЛОТ L1→L6 ЗАВЕРШЁН"
                            push_colored_log("[ГОТОВО] Полный цикл АВТОПИЛОТА L1→L6 завершён.")
                    except Exception as exc:
                        push_colored_log("[ОШИБКА] Сбой автопилота: " + str(exc))
                    finally:
                        active_proc[0] = None
                        is_busy[0] = False
                        set_brain_stage("idle")

                threading.Thread(target=_auto_chain, daemon=True).start()

            def run_one():
                t_digits = re.sub(r"\D", "", str(tic.value or ""))
                if not t_digits:
                    ui.notify("Введите числовой номер TIC для проверки 1 звезды!", color="warning")
                    return
                run_mod("branches/astro_cosmos/tic_blind_search.py", [], pass_tic=True, pass_sector=False, stage_id="bls")

            def stop_pr():
                is_busy[0] = False
                set_brain_stage("idle")
                with log_buf_lock:
                    pending_status[0] = "Остановлено оператором"
                if active_proc[0] is not None and active_proc[0].poll() is None:
                    _kill_process_tree(active_proc[0])
                    push_colored_log("[СТОП] Дерево процессов принудительно остановлено.")
                else:
                    push_colored_log("[СТОП] Активных задач нет.")

            with ui.column().classes("w-full sec-box gap-1.5"):
                ui.label("2. АВТОПИЛОТ И КОНТРОЛЬ").classes("text-[10px] font-semibold text-cyan-300 tracking-wider")
                ui.button("★ АВТОПИЛОТ 01 → 06", on_click=run_autopilot).classes("w-full btn-auto-clean").props("size=sm")
                with ui.row().classes("w-full gap-1.5 no-wrap"):
                    ui.button("🎯 1 ЗВЕЗДА (TIC)", on_click=run_one).classes("flex-1").props("outline color=amber size=sm")
                    ui.button("■ СТОП", on_click=stop_pr).classes("w-24 btn-stop-ruby").props("size=sm")

            with ui.column().classes("w-full sec-box gap-1.5"):
                ui.label("3. ПОШАГОВЫЕ УРОВНИ (L1 → L6)").classes("text-[10px] font-semibold text-slate-400 tracking-wider")
                for lbl, rel, ag, p_tic, p_sec, st_id, col_p in [
                    ("01 • 18 БАЗ + LOFAR/VLASS [L2]", "branches/astro_cosmos/recheck_all.py", [], True, False, "hub", "cyan"),
                    ("02 • СЕКТОРНЫЙ ПОИСК TESS [L1]", "branches/astro_cosmos/tic_blind_search.py", [], True, True, "bls", "amber"),
                    ("03 • DEEP CHECK + ФИЗИКА [L3]", "branches/astro_cosmos/deep_check.py", [], True, False, "phys", "cyan"),
                    ("04 • ЦЕНТРОИД TPF + DSS [L4]", "branches/astro_cosmos/centroid_check.py", [], True, False, "tpf", "emerald"),
                    ("05 • GOLD MCMC (R-hat<1.01) [L5]", "branches/astro_cosmos/gold_mcmc_fitter.py", [], True, False, "mcmc", "amber"),
                    ("06 • L6 СПЕКЛ / ПАКЕТ CTOI [L6]", "branches/astro_cosmos/16_cross_ctoi.py", [], True, False, "mcmc", "cyan"),
                ]:
                    ui.button(
                        lbl,
                        on_click=lambda r=rel, a=ag, pt=p_tic, ps=p_sec, sid=st_id: run_mod(r, a, pass_tic=pt, pass_sector=ps, stage_id=sid),
                    ).classes("w-full").props(f"outline align=left color={col_p} size=sm")

            with ui.column().classes("w-full sec-box gap-1.5"):
                ui.label("4. СПЕЦМОДУЛИ И ЭКЗОТИКА").classes("text-[10px] font-semibold text-slate-400 tracking-wider")
                with ui.row().classes("w-full gap-1.5 no-wrap"):
                    ui.button("07 • ROMAN/Линзы", on_click=lambda: run_mod("branches/astro_cosmos/roman_wfi_hunter.py", [], stage_id="rom")).classes("flex-1").props("outline color=purple size=sm")
                    ui.button("08 • SHIFT-STACK", on_click=lambda: run_mod("branches/astro_cosmos/comet_shift_stack.py", [], pass_tic=True, stage_id="shf")).classes("flex-1").props("outline color=teal size=sm")
                with ui.row().classes("w-full gap-1.5 no-wrap"):
                    ui.button("09 • ВСПЫШКИ / СВ", on_click=lambda: run_mod("branches/astro_cosmos/flare_hunter.py", [], pass_tic=True, pass_sector=True, stage_id="ast")).classes("flex-1").props("outline color=orange size=sm")
                    ui.button("🛰️ ROMAN LIVE", on_click=lambda: run_mod("branches/astro_cosmos/roman_wfi_hunter.py", ["--mode", "mast"], stage_id="rom")).classes("flex-1").props("outline color=pink size=sm")

            with ui.row().classes("w-full gap-1.5 no-wrap pt-0.5"):
                ui.button("🧹 КЭШ", on_click=run_cache_maintenance).classes("flex-1").props("outline color=amber size=sm")
                ui.button("📊 ОТЧЁТ", on_click=lambda: run_mod("branches/astro_cosmos/make_html.py", [], stage_id="mcmc")).classes("flex-1").props("outline color=emerald size=sm")

        with ui.splitter(value=42).classes("flex-1 min-w-0 items-stretch gap-2") as sp:
            with sp.before:
                with ui.card().classes("glass-card w-full h-full min-w-0 p-3 items-center gap-2 text-slate-200"):
                    ui.label("NEURO-CORE U // 3D-МОЗГ И ЧИП MAX-CORE").classes("text-xs font-bold text-cyan-300")
                    build_hologram_scene(on_log=push_colored_log)
                    n_al, m_al, pct = get_al_progress()
                    with ui.row().classes("w-full items-center justify-between px-1"):
                        al_lbl = ui.label(f"БАЗА ИИ (ACTIVE LEARNING): {n_al} / {m_al} сэмплов ({pct}%)").classes("text-xs text-amber-300")
                        ui.button("🧠 ДООБУЧИТЬ ИИ", on_click=lambda: run_mod("branches/astro_cosmos/train_v5.py", [], stage_id="train")).props("outline color=purple size=sm")

                    def _sync_al_and_brain():
                        na, ma, p_val = get_al_progress()
                        al_lbl.set_text(f"БАЗА ИИ (ACTIVE LEARNING): {na} / {ma} сэмплов ({p_val}%)")
                        ui.run_javascript(f"if(window._exoSetBrainFill)window._exoSetBrainFill({float(p_val)});")

                    ui.timer(5.0, _sync_al_and_brain)
                    with ui.grid(columns=5).classes("w-full gap-1.5 mt-1"):
                        for L in LAYERS:
                            ui.button(
                                str(L.get("id", "")) + " • " + str(L.get("s", "")),
                                on_click=lambda x=L: open_layer(x),
                            ).classes("layer-chip-btn").style("border:1px solid " + str(L.get("c", "#38bdf8")) + ";color:" + str(L.get("c", "#38bdf8")) + ";font-size:10px").props("flat dense")

            with sp.after:
                with ui.card().classes("glass-card w-full h-full min-w-0 p-3 gap-2 text-slate-200"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("ЖИВОЙ ТЕРМИНАЛ ЦУП (РАСШИРЕННЫЙ)").classes("text-xs font-bold text-emerald-300")
                        tsup_status_lbl.append(ui.label("Ожидание запуска").classes("text-[11px] font-mono text-cyan-300 truncate max-w-[340px]"))
                        ui.button("ОЧИСТИТЬ", on_click=lambda: log_box[0].clear()).props("flat dense color=slate size=xs")
                    tsup_progress.append(ui.linear_progress(value=0.0, show_value=False).props("color=cyan track-color=grey-9 size=4px").classes("w-full rounded"))
                    log_box.append(
                        ui.log(max_lines=600).classes(
                            "tsup-log w-full flex-1 min-h-[620px] bg-slate-950/90 text-xs font-mono text-emerald-300"
                        )
                    )


ui.run(title="EXOAI HUNTER v5.0", dark=True, native=True, window_size=(1560, 920))
