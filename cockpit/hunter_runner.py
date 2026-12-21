import os, sys, ctypes, subprocess, time, numpy as np
from pathlib import Path

CORE_DIR = Path(r"K:\OPERATSIYA_U_PLATFORM")
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

_GPU_CACHE = {"ts": 0.0, "text": ""}
_DISK_CACHE = {"ts": 0.0, "text": "Кэш: 0 МБ"}


def _detect_gpu_info():
    now = time.time()
    if now - _GPU_CACHE["ts"] < 2.5 and _GPU_CACHE["text"]:
        return _GPU_CACHE["text"]

    info = ""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            creationflags=0x08000000 if os.name == "nt" else 0,
        ).decode("utf-8", errors="ignore").strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 5:
                gname = parts[0].replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
                util, m_used, m_tot, temp = parts[1], parts[2], parts[3], parts[4]
                info = f"GPU: {gname} ({util}%, {m_used}/{m_tot} МБ, {temp}°C)"
    except Exception:
        pass

    if not info:
        try:
            import torch
            if torch.cuda.is_available():
                gname = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
                vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
                info = f"GPU: {gname} ({vram_gb} ГБ VRAM)"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                info = "GPU: Apple Silicon MPS"
        except Exception:
            pass

    if not info:
        cores = os.cpu_count() or 2
        info = f"CPU Multi-Core ({cores} потоков)"

    _GPU_CACHE["ts"] = now
    _GPU_CACHE["text"] = info
    return info


def _get_cache_size_str():
    now = time.time()
    if now - _DISK_CACHE["ts"] < 15.0:
        return _DISK_CACHE["text"]

    total_bytes = 0
    astro_dir = CORE_DIR / "branches" / "astro_cosmos"
    for sub in ("fits_cache", "npz_cache", "sector_cache"):
        p = astro_dir / sub
        if p.exists():
            try:
                for entry in os.scandir(p):
                    if entry.is_file():
                        total_bytes += entry.stat().st_size
            except Exception:
                pass

    if total_bytes >= 1024 ** 3:
        res = f"Кэш: {total_bytes / (1024 ** 3):.2f} ГБ"
    else:
        res = f"Кэш: {total_bytes / (1024 ** 2):.0f} МБ"

    _DISK_CACHE["ts"] = now
    _DISK_CACHE["text"] = res
    return res


def get_hw_summary():
    cores = os.cpu_count() or 2
    ram_tot = 8.0
    ram_used = 0.0
    try:
        class MS(ctypes.Structure):
            _fields_ = [
                ("l", ctypes.c_ulong), ("m", ctypes.c_ulong),
                ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong),
                ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                ("ev", ctypes.c_ulonglong),
            ]
        st = MS(l=ctypes.sizeof(MS))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        ram_tot = round(st.tp / (1024 ** 3), 1)
        ram_used = round((st.tp - st.ap) / (1024 ** 3), 1)
    except Exception:
        pass

    gpu_str = _detect_gpu_info()
    cache_str = _get_cache_size_str()
    eco_tag = " [4GB-ECO]" if ram_tot <= 6.0 else ""
    ram_str = f"RAM: {ram_used}/{ram_tot} ГБ" if ram_used > 0 else f"RAM: {ram_tot} ГБ ({cores} п.)"
    return f"{gpu_str} | {ram_str} | {cache_str}{eco_tag}"


def get_al_progress():
    f = CORE_DIR / "results" / "training_feedback" / "feedback_samples.npz"
    if not f.exists():
        return 0, 250, 0
    try:
        d = np.load(f)
        n = int(len(d[d.files[0]])) if d.files else 0
        return n, 250, min(100, int(n * 100 / 250))
    except Exception:
        return 0, 250, 0


def voice_stub_check(phrase):
    if any(ord(ch) in range(65, 123) and ch.isalpha() for ch in phrase):
        return "[VOICE-STUB] БЛОКИРОВКА: английский язык запрещён (только RU-RU)."
    return f"[VOICE-STUB RU] Принято в тестовый буфер (к Хантеру НЕ подключено): {phrase}"


def build_cmd(script_rel, args):
    target = CORE_DIR / script_rel
    clean = []
    it = iter(args)
    for a in it:
        if str(a).strip() == "--tic":
            v = next(it, "")
            d = __import__("re").sub(r"\D", "", str(v))
            if d:
                clean.extend(["--tic", d])
        elif str(a).strip():
            clean.append(str(a).strip())
    return [sys.executable, "-u", str(target)] + clean
