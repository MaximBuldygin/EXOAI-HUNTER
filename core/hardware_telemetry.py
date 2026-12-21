import os
import time
import shutil
import subprocess
import platform
import threading

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False


class HardwareTelemetry:
    """
    Аппаратные датчики для ядра EXOAI HUNTER v5.0 / Операция «Ы» (RTX 3060 + CPU/RAM/Disk):
    - Прямой опрос драйвера NVIDIA через pynvml (~0.2 мс вместо 300 мс на nvidia-smi) + фолбэк на nvidia-smi
    - TTL-кэш среза (0.8 сек) + опциональный фоновый неблокирующий поллер (чтение за 0.001 мс)
    - Тепловой и VRAM-предохранитель check_health_guard() с автосбросом кэша CUDA
    - 100% обратная совместимость интерфейса (get_gpu_metrics, get_system_metrics, snapshot, format_status_bar)
    """

    def __init__(self, watch_dir=".", cache_ttl_sec: float = 0.8, background_poll: bool = True):
        self.watch_dir = os.path.abspath(watch_dir)
        self.cache_ttl_sec = max(0.1, float(cache_ttl_sec))
        self.gpu_available = HAS_TORCH and torch.cuda.is_available()
        self.gpu_name = torch.cuda.get_device_name(0) if self.gpu_available else "CPU Mode"

        self._lock = threading.Lock()
        self._last_gpu = None
        self._last_gpu_ts = 0.0
        self._last_sys = None
        self._last_sys_ts = 0.0

        self._nvml_handle = None
        if self.gpu_available and HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                self._nvml_handle = None

        if HAS_PSUTIL:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass

        self._stop_evt = threading.Event()
        self._bg_thread = None
        if background_poll:
            self._bg_thread = threading.Thread(target=self._poll_loop, name="HwTelemetryPoller", daemon=True)
            self._bg_thread.start()

    def _poll_loop(self):
        while not self._stop_evt.is_set():
            try:
                self._refresh_gpu_uncached()
                self._refresh_sys_uncached()
            except Exception:
                pass
            self._stop_evt.wait(max(0.8, self.cache_ttl_sec))

    def stop(self):
        self._stop_evt.set()

    def _refresh_gpu_uncached(self) -> dict:
        metrics = {
            "available": self.gpu_available,
            "name": self.gpu_name,
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "vram_pct": 0.0,
            "temp_c": None,
            "util_pct": None,
        }

        if self.gpu_available:
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                used_b = total_b - free_b
                metrics["vram_used_mb"] = round(used_b / (1024 ** 2), 1)
                metrics["vram_total_mb"] = round(total_b / (1024 ** 2), 1)
                metrics["vram_pct"] = round((used_b / total_b) * 100.0, 1) if total_b > 0 else 0.0
            except Exception:
                pass

        if self._nvml_handle is not None:
            try:
                temp = pynvml.nvmlDeviceGetTemperature(self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                metrics["temp_c"] = int(temp)
                metrics["util_pct"] = int(util.gpu)
                metrics["vram_used_mb"] = round(mem.used / (1024 ** 2), 1)
                metrics["vram_total_mb"] = round(mem.total / (1024 ** 2), 1)
                if metrics["vram_total_mb"] > 0:
                    metrics["vram_pct"] = round((metrics["vram_used_mb"] / metrics["vram_total_mb"]) * 100.0, 1)
                with self._lock:
                    self._last_gpu = metrics
                    self._last_gpu_ts = time.time()
                return metrics
            except Exception:
                pass

        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits"
            ]
            startupinfo = None
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, startupinfo=startupinfo, timeout=1.5)
            line = out.decode("utf-8", errors="ignore").strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                metrics["temp_c"] = int(float(parts[0]))
                metrics["util_pct"] = int(float(parts[1]))
                metrics["vram_used_mb"] = round(float(parts[2]), 1)
                metrics["vram_total_mb"] = round(float(parts[3]), 1)
                if metrics["vram_total_mb"] > 0:
                    metrics["vram_pct"] = round((metrics["vram_used_mb"] / metrics["vram_total_mb"]) * 100.0, 1)
        except Exception:
            pass

        with self._lock:
            self._last_gpu = metrics
            self._last_gpu_ts = time.time()
        return metrics

    def get_gpu_metrics(self):
        """Читает VRAM и температуру/загрузку GPU из кэша или драйвера без блокировки UI."""
        now = time.time()
        with self._lock:
            if self._last_gpu is not None and (now - self._last_gpu_ts) <= (self.cache_ttl_sec * 2.0):
                return dict(self._last_gpu)
        return self._refresh_gpu_uncached()

    def _refresh_sys_uncached(self) -> dict:
        cpu_pct = 0.0
        ram_used_gb = 0.0
        ram_total_gb = 0.0
        ram_pct = 0.0

        if HAS_PSUTIL:
            try:
                cpu_pct = psutil.cpu_percent(interval=None)
                vm = psutil.virtual_memory()
                ram_used_gb = round(vm.used / (1024 ** 3), 2)
                ram_total_gb = round(vm.total / (1024 ** 3), 2)
                ram_pct = vm.percent
            except Exception:
                pass

        disk_free_gb = 0.0
        try:
            _, _, free_b = shutil.disk_usage(self.watch_dir)
            disk_free_gb = round(free_b / (1024 ** 3), 1)
        except Exception:
            pass

        res = {
            "os": f"{platform.system()} {platform.release()}",
            "cpu_pct": round(cpu_pct, 1),
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "ram_pct": round(ram_pct, 1),
            "disk_free_gb": disk_free_gb,
        }
        with self._lock:
            self._last_sys = res
            self._last_sys_ts = time.time()
        return res

    def get_system_metrics(self):
        """Читает нагрузку CPU, RAM и свободное место на диске."""
        now = time.time()
        with self._lock:
            if self._last_sys is not None and (now - self._last_sys_ts) <= (self.cache_ttl_sec * 2.0):
                return dict(self._last_sys)
        return self._refresh_sys_uncached()

    def check_health_guard(self, max_temp_c: int = 83, max_vram_pct: float = 90.0, auto_clear_vram: bool = True) -> dict:
        """
        Тепловой и ресурсный предохранитель (Thermal & VRAM Guard):
        - Возвращает status: OK | WARM | CRITICAL
        - При превышении порога VRAM автоматически освобождает неиспользуемый кэш CUDA
        """
        g = self.get_gpu_metrics()
        s = self.get_system_metrics()
        reasons = []
        status = "OK"

        temp = g.get("temp_c")
        vram_p = float(g.get("vram_pct") or 0.0)
        ram_p = float(s.get("ram_pct") or 0.0)

        if temp is not None:
            if temp >= max_temp_c:
                status = "CRITICAL"
                reasons.append(f"GPU Temp {temp}°C >= {max_temp_c}°C")
            elif temp >= (max_temp_c - 6):
                if status == "OK":
                    status = "WARM"
                reasons.append(f"GPU Temp {temp}°C")

        if g.get("available") and vram_p >= max_vram_pct:
            status = "CRITICAL"
            reasons.append(f"VRAM {vram_p:.1f}% >= {max_vram_pct:.0f}%")
            if auto_clear_vram and HAS_TORCH:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        if ram_p >= 92.0:
            if status == "OK":
                status = "WARM"
            reasons.append(f"RAM {ram_p:.1f}%")

        return {"status": status, "reasons": reasons, "gpu": g, "sys": s}

    def snapshot(self):
        """Возвращает полный срез телеметрии в виде словаря."""
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu": self.get_gpu_metrics(),
            "sys": self.get_system_metrics(),
        }

    def format_status_bar(self):
        """Компактная строка для статус-бара в кокпите и planet_hunter_gui.pyw."""
        snap = self.snapshot()
        g = snap["gpu"]
        s = snap["sys"]

        if g["available"]:
            temp_str = f" | {g['temp_c']}°C" if g["temp_c"] is not None else ""
            util_str = f" ({g['util_pct']}%)" if g["util_pct"] is not None else ""
            gpu_part = f"GPU: {g['vram_used_mb']:.0f}/{g['vram_total_mb']:.0f} MB{util_str}{temp_str}"
        else:
            gpu_part = "GPU: CPU-режим"

        ram_part = f"RAM: {s['ram_used_gb']:.1f}/{s['ram_total_gb']:.1f} GB" if s["ram_total_gb"] > 0 else "RAM: N/A"
        cpu_part = f"CPU: {s['cpu_pct']:.0f}%" if HAS_PSUTIL else "CPU: N/A"
        disk_part = f"Диск: {s['disk_free_gb']:.1f} GB"

        return f"{gpu_part}  ||  {cpu_part} | {ram_part} | {disk_part}"


if __name__ == "__main__":
    tel = HardwareTelemetry(background_poll=False)
    print("=== ТЕСТ ДАТЧИКОВ ОПЕРАЦИИ «Ы» ===")
    print("Статус-бар:", tel.format_status_bar())
    print("Проверка здоровья:", tel.check_health_guard())
