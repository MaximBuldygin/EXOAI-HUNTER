import os
import shutil
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR / "EXOAI_HUNTER_v3_Release"
ZIP_FILE = BASE_DIR / "EXOAI_HUNTER_v3.0_Release.zip"

README_TEXT = """====================================================================
  EXOAI HUNTER v3.0 — ПОИСК И ВАЛИДАЦИЯ ЭКЗОПЛАНЕТ (ИНСТРУКЦИЯ)
====================================================================

1. ПРЯМАЯ ССЫЛКА-ПРИГЛАШЕНИЕ В ГРУППУ EXOAI HUNTER (ZOONIVERSE):
   https://www.zooniverse.org/groups/3035675?join_token=d4bf34e0ce367fb0
   - Откройте ссылку в браузере и войдите/зарегистрируйтесь на Zooniverse.
   - Присоединитесь к группе EXOAI HUNTER для учёта статистики находок.

2. КАТАЛОГ ПРОВЕРКИ КАНДИДАТОВ (NASA EXOFOP-TESS):
   https://exofop.ipac.caltech.edu/tess/

3. ЗАПУСК ПРОГРАММЫ:
   - Запустите файл PlanetHunter.exe (или planet_hunter_gui.pyw).
   - Для работы нейросети TransitNet v3 (CUDA/CPU) и скриптов убедитесь,
     что установлен Python 3.12 и пакеты из requirements.txt.

4. КОНВЕЙЕР ПОИСКА И ПРОВЕРКИ (PIPELINE v3.0):
   - Этап 1: Секторный поиск TESS (tic_blind_search.py) с предзагрузкой
     MAST, NPZ-кэшем и нейросетью TransitNet v3 (точность 95.4%).
   - Этап 2: Перекрёстная проверка по 10 базам (recheck_all.py: NASA,
     ExoFOP, SIMBAD, Gaia DR3, TESS EB, ZTF и др.).
   - Этап 3: Астрофизический Deep Check (deep_check.py) с тестом формы
     дна (U vs V), вторичного затмения и авто-отсевом объектов Rp > 22 Re.
   - Этап 4: Многосекторный анализ центроида пикселей TPF (centroid_check.py)
     для исключения фоновых затменных двойных (NEB).
   - Этап 5: Интерактивное HTML-досье (make_html.py) и публикация без
     дублей (publish_manager.py).
====================================================================
"""

URL_SHORTCUT = """[InternetShortcut]
URL=https://www.zooniverse.org/groups/3035675?join_token=d4bf34e0ce367fb0
"""

EXCLUDE_SCRIPTS = {
    "make_release_zip.py",
    "ai_voice_analyst.py",
    "chikita_gui.py",
    "planet_hunter.py",
    "planet_hunter_gui_OLD.py",
    "recheck_all_8bases.py",
    "train_v3_fast.py",
    "train_v3_real_less.py",
}

EXCLUDE_MODELS = {
    "transit_model.pth",
    "transit_model_v2.pth",
    "transit_model_v2_backup.pth",
}

def build_release():
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR, ignore_errors=True)
    if ZIP_FILE.exists():
        ZIP_FILE.unlink()

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("results", "deep_plots", "candidate_dossiers", "new_planet_candidates"):
        (DIST_DIR / sub).mkdir(exist_ok=True)

    exe_path = BASE_DIR / "PlanetHunter.exe"
    if exe_path.exists():
        shutil.copy2(exe_path, DIST_DIR / "PlanetHunter.exe")

    internal_dir = BASE_DIR / "_internal"
    if internal_dir.exists():
        shutil.copytree(internal_dir, DIST_DIR / "_internal", dirs_exist_ok=True)

    for ext in ("*.py", "*.pyw", "*.bat"):
        for item in BASE_DIR.glob(ext):
            if item.name in EXCLUDE_SCRIPTS:
                continue
            shutil.copy2(item, DIST_DIR / item.name)

    for item in BASE_DIR.glob("*.pth"):
        if item.name in EXCLUDE_MODELS:
            continue
        shutil.copy2(item, DIST_DIR / item.name)

    for extra in ("README.md", "requirements.txt", "LICENSE"):
        p = BASE_DIR / extra
        if p.exists():
            shutil.copy2(p, DIST_DIR / extra)

    (DIST_DIR / "published_history.json").write_text("{}", encoding="utf-8")
    (DIST_DIR / "new_planet_candidates.txt").write_text("", encoding="utf-8")
    (DIST_DIR / "otchet_kandidaty.txt").write_text("", encoding="utf-8")
    (DIST_DIR / "checked_stars.txt").write_text("", encoding="utf-8")
    (DIST_DIR / "scanned_regions.csv").write_text("sector,ra,dec,tic_id,date\n", encoding="utf-8")

    (DIST_DIR / "README_ИНСТРУКЦИЯ.txt").write_text(README_TEXT, encoding="utf-8")
    (DIST_DIR / "Группа_EXOAI_HUNTER.url").write_text(URL_SHORTCUT, encoding="utf-8")

    with zipfile.ZipFile(ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in DIST_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(DIST_DIR))

    shutil.rmtree(DIST_DIR, ignore_errors=True)
    size_mb = ZIP_FILE.stat().st_size / (1024 * 1024)
    print(f"[OK] Чистый релиз-архив v3.0 создан: {ZIP_FILE} ({size_mb:.2f} МБ)")

if __name__ == "__main__":
    build_release()
