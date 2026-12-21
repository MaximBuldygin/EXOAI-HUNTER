import os
import time
import shutil
import subprocess
import platform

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


class HardwareTelemetry:
    """Аппаратные датчики для ядра EXOAI HUNTER v5.0 / Операция «Ы» (RTX 3060 + CPU/RAM/Disk)."""

    def __init__(self, watch_dir="."):
        self.watch_dir = os.path.abspath(watch_dir)
        self.gpu_available = HAS_TORCH and torch.cuda.is_available()
        self.gpu_name = torch.cuda.get_device_name(0) if self.gpu_available else "CPU Mode"

    def get_gpu_metrics(self):
        """Читает VRAM через PyTorch и температуру/загрузку GPU через nvidia-smi."""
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

        return metrics

    def get_system_metrics(self):
        """Читает нагрузку CPU, RAM и свободное место на диске."""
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

        return {
            "os": f"{platform.system()} {platform.release()}",
            "cpu_pct": round(cpu_pct, 1),
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "ram_pct": round(ram_pct, 1),
            "disk_free_gb": disk_free_gb,
        }

    def snapshot(self):
        """Возвращает полный срез телеметрии в виде словаря."""
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu": self.get_gpu_metrics(),
            "sys": self.get_system_metrics(),
        }

    def format_status_bar(self):
        """Компактная строка для статус-бара в planet_hunter_gui.pyw."""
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
    tel = HardwareTelemetry()
    print("=== ТЕСТ ДАТЧИКОВ ОПЕРАЦИИ «Ы» ===")
    print("Статус-бар:", tel.format_status_bar())
    print("Полный снимок:", tel.snapshot())
