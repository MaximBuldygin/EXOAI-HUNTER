#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COCKPIT_DIR = ROOT / "cockpit"
CORE_DIR = ROOT / "core"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("EXOAI_RESULTS_DIR", str(RESULTS_DIR))
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

if __name__ == "__main__":
    subprocess.run([sys.executable, str(COCKPIT_DIR / "hunter_cockpit.py")], cwd=str(COCKPIT_DIR))
