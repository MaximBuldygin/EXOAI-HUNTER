#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Clean Release & Zenodo Archive Builder
Control Word: РОМА-402 / CLARET-41
Packages clean source code, GUI (.pyw), trained TransitNet v4 weights (.pth, .pkl),
documentation (README.md, LICENSE), and CITATION.cff into EXOAI_HUNTER_v4.0.2_Release.zip
while excluding heavy FITS/TPF/NPZ caches, sector caches, and personal session logs.
"""

import os
import json
import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_NAME = "EXOAI_HUNTER"
VERSION = "v4.0.2"
CONTROL_TAG = "РОМА-402 / CLARET-41"
BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR / "dist"
ARCHIVE_NAME = f"{PROJECT_NAME}_{VERSION}_Release.zip"

INCLUDE_EXTENSIONS = {
    ".py", ".pyw", ".pth", ".pt", ".pkl", ".onnx", ".md", ".txt", ".cff", ".yaml", ".yml", ".bat", ".sh"
}

EXCLUDE_DIRS = {
    "__pycache__", ".git", ".venv", ".venv_exe_cpu", "venv", "env", "dist", "build", "build_exe_tmp",
    "fits_cache", "npz_cache", "sector_cache", "tpf_cache", "cache", "assets", "data", "models",
    "mast_cache", "mastDownload", "results", "deep_plots", "plots",
    "temp", "tmp", ".idea", ".vscode"
}

EXCLUDE_FILES = {
    "scanned_tics.txt",
    "tic_meta_cache.json",
    "coords_cache.json",
    "recheck_10bases_cache.json",
    "gui_settings.json",
    "EXOAI_HUNTER_v4_Report.html",
    "otchet_kandidaty.html",
    "otchet_kandidaty.txt",
}

EXCLUDE_EXTENSIONS = {
    ".fits", ".fit", ".tpf", ".npz", ".log", ".zip", ".tar", ".gz", ".csv", ".html"
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_citation_cff(base_dir: Path):
    cff_path = base_dir / "CITATION.cff"
    if not cff_path.exists():
        content = (
            "cff-version: 1.2.0\n"
            "message: \"If you use EXOAI HUNTER in your astronomical research, please cite it as below.\"\n"
            "title: \"EXOAI HUNTER (PlanetHunter): Deep Learning & Claret Quadratic Limb-Darkening Pipeline for TESS Exoplanet Discovery\"\n"
            f"version: \"{VERSION}\"\n"
            f"date-released: \"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}\"\n"
            "authors:\n"
            "  - name: \"Maxim (EXOAI HUNTER Project)\"\n"
            "keywords:\n"
            "  - exoplanets\n"
            "  - TESS\n"
            "  - transit-photometry\n"
            "  - claret-limb-darkening\n"
            "  - deep-learning\n"
            "  - Gaia-DR4\n"
            "  - CHEOPS\n"
            "  - PLATO\n"
            "  - NGTS\n"
            "license: MIT\n"
        )
        cff_path.write_text(content, encoding="utf-8")


def build_release_archive():
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    ensure_citation_cff(BASE_DIR)

    archive_path = DIST_DIR / ARCHIVE_NAME
    manifest = {
        "project": PROJECT_NAME,
        "version": VERSION,
        "control_word": CONTROL_TAG,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "files": []
    }

    added_count = 0
    total_uncompressed = 0

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for root, dirs, files in os.walk(BASE_DIR):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not d.startswith(".")]
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel_path = fpath.relative_to(BASE_DIR)

                if fpath == archive_path:
                    continue
                if fname in EXCLUDE_FILES:
                    continue
                if fpath.suffix.lower() in EXCLUDE_EXTENSIONS:
                    continue
                if fpath.suffix.lower() not in INCLUDE_EXTENSIONS and fname not in {"LICENSE", "README"}:
                    continue

                arcname = f"{PROJECT_NAME}_{VERSION}/{rel_path.as_posix()}"
                zf.write(fpath, arcname=arcname)

                fsize = fpath.stat().st_size
                total_uncompressed += fsize
                added_count += 1
                manifest["files"].append({
                    "path": rel_path.as_posix(),
                    "bytes": fsize,
                    "sha256": compute_sha256(fpath)
                })

        manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
        zf.writestr(f"{PROJECT_NAME}_{VERSION}/RELEASE_MANIFEST.json", manifest_bytes)

    zip_size_mb = archive_path.stat().st_size / (1024 ** 2)
    print(f"[OK] Built clean release: {archive_path} ({zip_size_mb:.2f} MB compressed from {total_uncompressed / (1024 ** 2):.2f} MB)")
    print(f"[OK] Total packaged files: {added_count} + RELEASE_MANIFEST.json")
    print("[INFO] Ready for GitHub Release & Zenodo DOI registration.")


if __name__ == "__main__":
    build_release_archive()
