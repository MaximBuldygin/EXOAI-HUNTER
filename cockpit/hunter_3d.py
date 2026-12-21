from pathlib import Path
import numpy as np
from nicegui import app, ui

app.add_static_files("/exo_assets", str(Path(__file__).resolve().parent))
FEEDBACK_NPZ = Path(r"K:\OPERATSIYA_U_PLATFORM\results\training_feedback\feedback_samples.npz")


def _read_brain_charge():
    if not FEEDBACK_NPZ.exists():
        return 0, 250, 0
    try:
        d = np.load(FEEDBACK_NPZ, allow_pickle=False)
        n = int(len(d[d.files[0]])) if d.files else 0
        pct = min(100, int(round(n * 100.0 / 250.0)))
        return n, 250, pct
    except Exception:
        return 0, 250, 0


def build_3d_viewport(on_layer_click=None, on_log=None):
    st = {"eco": False}
    n_init, m_init, pct_init = _read_brain_charge()

    with ui.card().classes("w-full flex-1 bg-[#020612] border border-cyan-500/30 p-2 relative overflow-hidden flex flex-col"):
        with ui.row().classes("w-full items-center justify-between px-2 py-1 border-b border-cyan-500/20"):
            ui.label("MAX-CORE // КАПИЛЛЯРНЫЙ МОЗГ NEURO-CORE U").classes("text-cyan-300 font-bold text-xs")
            charge_lbl = ui.label(f"ЗАРЯД ПАМЯТИ ИИ: {pct_init}% ({n_init}/{m_init})").classes(
                "text-[11px] font-mono font-bold " + ("text-emerald-300" if pct_init >= 100 else "text-amber-300")
            )
            with ui.row().classes("gap-1"):
                ui.button("СИНТЕЗ", on_click=lambda: ui.run_javascript("if(window._exoSynth)window._exoSynth()")).props("dense flat color=amber")
                eco_b = ui.button("ECO", on_click=lambda: t_eco()).props("dense flat color=cyan")

        info = ui.label("Клик по зоне мозга или звезде — карточка • ЛКМ — вращать • Колесо — зум").classes("text-[11px] text-cyan-200 px-2")
        ui.html(
            chr(60) + "canvas id=brainMainCvs style=width:100%;height:490px;display:block;border-radius:8px;cursor:grab;" + chr(62) + chr(60) + "/canvas" + chr(62)
        ).classes("w-full flex-1")

        def sync_brain_charge():
            n, m, pct = _read_brain_charge()
            charge_lbl.text = f"ЗАРЯД ПАМЯТИ ИИ: {pct}% ({n}/{m})"
            if pct >= 100:
                charge_lbl.classes(remove="text-amber-300", add="text-emerald-300")
            else:
                charge_lbl.classes(remove="text-emerald-300", add="text-amber-300")
            ui.run_javascript(f"window._exoBrainCharge={pct};if(window._exoSetBrainFill)window._exoSetBrainFill({pct});")

        ui.timer(5.0, sync_brain_charge)

        def on_pick(d):
            info.text = d["title"] + " — " + d["desc"]
            if on_log:
                on_log("[NEURO] " + d["title"])
            if on_layer_click and d.get("idx", -1) >= 0:
                on_layer_click(d["idx"])

        def t_eco():
            st["eco"] = not st["eco"]
            eco_b.text = "ECO: ВКЛ" if st["eco"] else "ECO"
            ui.run_javascript("window._exoEco=" + str(st["eco"]).lower())

        ui.on("exo_neuro_pick", lambda e: on_pick(e.args))
        ui.add_body_html(chr(60) + "script src=/exo_assets/neuro_3d.js" + chr(62) + chr(60) + "/script" + chr(62))


build_hologram_scene = build_3d_viewport
