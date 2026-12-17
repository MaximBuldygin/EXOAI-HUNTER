#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Lightweight Portable Win64 .EXE Builder (CPU PyTorch + Full Submodules)
Control Word: CLARET-41
Builds a self-contained portable Windows executable (~290-320 MB ZIP) without heavy 3 GB CUDA libraries.
Uses --collect-submodules and --collect-data for lightkurve, astroquery, astropy, and pyvo.
"""

import os
import sys
import shutil
import zipfile
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv_exe_cpu"
BUILD_TMP = BASE_DIR / "build_exe_tmp"
DIST_DIR = BASE_DIR / "dist"
APP_NAME = "EXOAI_HUNTER_v4.0.2"
PORTABLE_DIR = DIST_DIR / f"{APP_NAME}_Win64_Portable"
ZIP_PATH = DIST_DIR / f"{APP_NAME}_Win64_Portable.zip"

PYTHON_MODULES = [
    "planet_hunter_gui.pyw",
    "exoai_core.py",
    "tic_blind_search.py",
    "recheck_all.py",
    "deep_check.py",
    "centroid_check.py",
    "make_html.py",
    "train_v4.py", "train_gold_benchmarks.py",
]

DATA_FILES = [
    "transit_model_v4.pth", "transit_ensemble_v4.pkl",
    "transit_model_v3.pth",
    "README.md",
    "CITATION.cff",
    "LICENSE",
    "requirements.txt",
]

def run_cmd(cmd, cwd=BASE_DIR):
    print(f">>> {' '.join(str(x) for x in cmd)}", flush=True)
    res = subprocess.run([str(x) for x in cmd], cwd=str(cwd))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {cmd}")

def main():
    print("==================================================================", flush=True)
    print("  EXOAI HUNTER v4.0.2 — СБОРКА ПОРТАТИВНОГО .EXE (FULL SUBMODULES)", flush=True)
    print("==================================================================", flush=True)

    venv_py = VENV_DIR / "Scripts" / "python.exe"
    if not venv_py.exists():
        print("[STEP] 1/4 Создание чистого сборочного окружения .venv_exe_cpu...", flush=True)
        run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)])
    else:
        print("[STEP] 1/4 Окружение .venv_exe_cpu уже готово — используем кэш.", flush=True)

    print("[STEP] 2/4 Проверка лёгкого PyTorch (CPU)...", flush=True)
    check_torch = subprocess.run(
        [str(venv_py), "-c", "import torch; print(torch.__version__)"],
        capture_output=True, text=True
    )
    if check_torch.returncode != 0:
        run_cmd([venv_py, "-m", "pip", "install", "--upgrade", "pip"])
        run_cmd([
            venv_py, "-m", "pip", "install",
            "torch", "--index-url", "https://download.pytorch.org/whl/cpu"
        ])

    print("[STEP] 3/4 Проверка астрономических библиотек и PyInstaller...", flush=True)
    check_pkgs = subprocess.run(
        [str(venv_py), "-c", "import PyInstaller, lightkurve, astroquery, pyvo, matplotlib, pandas, scipy"],
        capture_output=True, text=True
    )
    if check_pkgs.returncode != 0:
        run_cmd([
            venv_py, "-m", "pip", "install",
            "pyinstaller", "numpy", "pandas", "scipy", "matplotlib",
            "astropy", "astroquery", "pyvo", "lightkurve", "requests", "batman-package"
        ])

    print("[STEP] 4/4 Компиляция автономного EXOAI_HUNTER_v4.0.2.exe...", flush=True)
    if PORTABLE_DIR.exists():
        shutil.rmtree(PORTABLE_DIR, ignore_errors=True)
    if BUILD_TMP.exists():
        shutil.rmtree(BUILD_TMP, ignore_errors=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    pyi_args = [
        venv_py, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name", APP_NAME,
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_TMP),
        "--specpath", str(BUILD_TMP),
        "--collect-submodules", "lightkurve",
        "--collect-submodules", "astroquery",
        "--collect-submodules", "pyvo",
        "--collect-data", "astropy",
        "--collect-data", "pyvo",
        "--collect-data", "astroquery",
        "--collect-data", "lightkurve",
        "--hidden-import", "batman",
        "--hidden-import", "scipy.special._cdflib",
        "--hidden-import", "scipy.ndimage",
        "--hidden-import", "skimage", "--hidden-import", "PIL.ImageTk",
    ]

    for mod in PYTHON_MODULES:
        mod_path = BASE_DIR / mod
        if mod_path.exists():
            pyi_args.extend(["--add-data", f"{mod_path};."])

    for df in DATA_FILES:
        df_path = BASE_DIR / df
        if df_path.exists():
            pyi_args.extend(["--add-data", f"{df_path};."])

    pyi_args.append(str(BASE_DIR / "planet_hunter_gui.pyw"))
    run_cmd(pyi_args)

    built_folder = DIST_DIR / APP_NAME
    if built_folder.exists():
        built_folder.rename(PORTABLE_DIR)

    for df in DATA_FILES:
        src = BASE_DIR / df
        if src.exists() and not (PORTABLE_DIR / df).exists():
            shutil.copy2(src, PORTABLE_DIR / df)

    (PORTABLE_DIR / "results").mkdir(exist_ok=True)
    (PORTABLE_DIR / "deep_plots").mkdir(exist_ok=True)

    print("[ZIP] Упаковка чистого портативного архива...", flush=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(PORTABLE_DIR):
            for fn in files:
                full_p = Path(root) / fn
                rel_p = full_p.relative_to(DIST_DIR)
                zf.write(full_p, arcname=str(rel_p))

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print("==================================================================", flush=True)
    print(f"[OK] Портативный .EXE пересобран: {PORTABLE_DIR / (APP_NAME + '.exe')}", flush=True)
    print(f"[OK] Готовый архив для раздачи: {ZIP_PATH} ({size_mb:.1f} МБ)", flush=True)
    print("==================================================================", flush=True)

if __name__ == "__main__":
    main()
