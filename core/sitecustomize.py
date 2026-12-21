#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v5.0 (ОПЕРАЦИЯ Ы) — Автопроброс путей core/ и защита вывода UTF-8 в Windows
"""

import os
import sys
import builtins
from pathlib import Path

_CORE_DIR = Path(__file__).resolve().parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass

_ORIG_PRINT = builtins.print


def _safe_print(*args, **kwargs):
    try:
        _ORIG_PRINT(*args, **kwargs)
    except (UnicodeEncodeError, ValueError, OSError):
        try:
            clean_args = [str(a).encode("utf-8", errors="replace").decode("utf-8", errors="replace") for a in args]
            _ORIG_PRINT(*clean_args, **kwargs)
        except Exception:
            pass


builtins.print = _safe_print
