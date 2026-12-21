#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
EXOAI HUNTER v5.0 — Universal Hardware Profiler & Adaptive Runtime Engine (core/universal_runtime.py)
Автоматическая адаптация платформы под любое железо пользователей по всему миру:
  - Видеокарты: NVIDIA CUDA (FP16 Tensor Cores / FP32), Apple Silicon MPS (M1/M2/M3/M4),
    AMD ROCm / DirectML, Intel XPU и чистый многоядерный CPU (x86_64 / ARM64)
  - Память (RAM и VRAM): автоматический расчёт безопасного размера батча, числа потоков
    и включение режима экономии памяти (low-RAM / mmap-only) на слабых ноутбуках (4–8 ГБ ОЗУ)
  - Платформа и пути: кроссплатформенный резолвер путей (Windows / Linux / macOS) с автоматическим
    откатом с K:\ на локальную директорию проекта, если диск K:\ отсутствует у пользователя
"""

import os
import sys
import json
import math
import platform
from pathlib import Path

try:
    import psutil
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False

try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


class UniversalRuntimeProfile:
    """Единый кроссплатформенный профиль железа и оптимальных лимитов для всех модулей L0–L7."""

    def __init__(self, base_dir: Path = None):
        self.os_name = platform.system()
        self.arch = platform.machine()
        self.cpu_cores_logical = max(1, os.cpu_count() or 2)
        self.cpu_cores_physical = self._detect_physical_cores()
        self.ram_total_gb = self._detect_ram_gb()

        self.backend = "cpu"
        self.device_str = "cpu"
        self.gpu_name = "CPU Fallback"
        self.vram_total_gb = 0.0
        self.use_fp16 = False

        self._detect_compute_backend()

        self.tier = self._classify_tier()
        self.batch_size = self._compute_optimal_batch_size()
        self.num_workers = self._compute_optimal_workers()
        self.max_cache_gb = self._compute_optimal_cache_gb()
        self.low_ram_mode = self.ram_total_gb < 10.0

        self.base_dir = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parents[1]
        self.results_dir = self.resolve_results_dir(self.base_dir)

    def _detect_physical_cores(self) -> int:
        if HAS_PSUTIL:
            try:
                c = psutil.cpu_count(logical=False)
                if c and c > 0:
                    return int(c)
            except Exception:
                pass
        return max(1, self.cpu_cores_logical // 2)

    def _detect_ram_gb(self) -> float:
        if HAS_PSUTIL:
            try:
                return round(psutil.virtual_memory().total / (1024 ** 3), 2)
            except Exception:
                pass
        try:
            if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                bytes_tot = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                return round(bytes_tot / (1024 ** 3), 2)
        except Exception:
            pass
        return 8.0

    def _detect_compute_backend(self):
        if not HAS_TORCH:
            self.backend = "numpy-cpu"
            self.device_str = "cpu"
            self.gpu_name = f"CPU ({self.cpu_cores_physical}C/{self.cpu_cores_logical}T)"
            return

        # 1. NVIDIA CUDA / AMD ROCm
        try:
            if torch.cuda.is_available():
                self.backend = "cuda"
                self.device_str = "cuda:0"
                props = torch.cuda.get_device_properties(0)
                self.gpu_name = str(props.name)
                self.vram_total_gb = round(props.total_memory / (1024 ** 3), 2)
                # FP16 Tensor Cores включаем только на архитектурах Turing/Ampere/Ada/Hopper (compute >= 7.0) и >= 3.5 ГБ VRAM
                major = getattr(props, "major", 0)
                self.use_fp16 = bool(major >= 7 and self.vram_total_gb >= 3.5)
                return
        except Exception:
            pass

        # 2. Apple Silicon MPS (macOS M1/M2/M3/M4)
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.backend = "mps"
                self.device_str = "mps"
                self.gpu_name = f"Apple Silicon MPS ({self.arch})"
                self.vram_total_gb = round(self.ram_total_gb * 0.65, 2)
                self.use_fp16 = False
                return
        except Exception:
            pass

        # 3. Intel XPU (Arc / Core Ultra)
        try:
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                self.backend = "xpu"
                self.device_str = "xpu:0"
                self.gpu_name = "Intel XPU"
                self.vram_total_gb = 4.0
                self.use_fp16 = True
                return
        except Exception:
            pass

        # 4. DirectML (Windows AMD / Intel GPU без CUDA)
        try:
            import torch_directml
            dml_dev = torch_directml.device()
            self.backend = "directml"
            self.device_str = str(dml_dev)
            self.gpu_name = "DirectML GPU (AMD/Intel)"
            self.vram_total_gb = 4.0
            self.use_fp16 = False
            return
        except Exception:
            pass

        # 5. Универсальный CPU fallback
        self.backend = "cpu"
        self.device_str = "cpu"
        self.gpu_name = f"CPU ({self.cpu_cores_physical}C/{self.cpu_cores_logical}T)"
        self.use_fp16 = False

    def _classify_tier(self) -> str:
        if self.backend in ("cuda", "mps", "xpu") and self.vram_total_gb >= 8.0 and self.ram_total_gb >= 12.0:
            return "ULTRA_GPU"
        if self.backend in ("cuda", "mps", "xpu", "directml") and self.vram_total_gb >= 3.5:
            return "BALANCED_GPU"
        if self.ram_total_gb >= 12.0 and self.cpu_cores_physical >= 4:
            return "WORKSTATION_CPU"
        return "ECO_LAPTOP"

    def _compute_optimal_batch_size(self) -> int:
        if self.tier == "ULTRA_GPU":
            return 256
        if self.tier == "BALANCED_GPU":
            return 128
        if self.tier == "WORKSTATION_CPU":
            return 64
        return 32

    def _compute_optimal_workers(self) -> int:
        if self.low_ram_mode:
            return 1
        return max(1, min(4, self.cpu_cores_physical // 2))

    def _compute_optimal_cache_gb(self) -> float:
        if self.low_ram_mode:
            return 1.0
        if self.ram_total_gb >= 32.0:
            return 4.0
        return 2.0

    @staticmethod
    def resolve_results_dir(fallback_base: Path) -> Path:
        """
        Универсальный резолвер папки результатов:
        если у автора подключён диск K:\OPERATSIYA_U_PLATFORM\results — использует его,
        у любого внешнего пользователя в мире автоматически создаёт локальную папку results/ рядом со скриптом.
        """
        env_override = os.environ.get("EXOAI_RESULTS_DIR", "").strip()
        if env_override:
            p = Path(env_override)
            p.mkdir(parents=True, exist_ok=True)
            return p

        author_dir = Path(r"K:\OPERATSIYA_U_PLATFORM\results")
        if author_dir.exists():
            return author_dir

        local_res = Path(fallback_base).resolve() / "results"
        local_res.mkdir(parents=True, exist_ok=True)
        return local_res

    def get_torch_device(self):
        if not HAS_TORCH:
            return None
        if self.backend == "directml":
            import torch_directml
            return torch_directml.device()
        return torch.device(self.device_str)

    def apply_env_tuning(self):
        """Настраивает число потоков BLAS/OpenMP и память PyTorch под конкретный ПК пользователя."""
        cpu_threads = str(max(1, min(8, self.cpu_cores_physical)))
        os.environ.setdefault("OMP_NUM_THREADS", cpu_threads)
        os.environ.setdefault("MKL_NUM_THREADS", cpu_threads)
        if HAS_TORCH:
            try:
                torch.set_num_threads(int(cpu_threads))
            except Exception:
                pass
            if self.backend == "cuda":
                try:
                    torch.backends.cudnn.benchmark = True
                except Exception:
                    pass

    def to_dict(self) -> dict:
        return {
            "os": f"{self.os_name} ({self.arch})",
            "tier": self.tier,
            "backend": self.backend,
            "device": self.device_str,
            "accelerator": self.gpu_name,
            "vram_gb": self.vram_total_gb,
            "ram_gb": self.ram_total_gb,
            "cpu_cores": f"{self.cpu_cores_physical}P/{self.cpu_cores_logical}L",
            "fp16_amp": self.use_fp16,
            "batch_size": self.batch_size,
            "workers": self.num_workers,
            "max_cache_gb": self.max_cache_gb,
            "low_ram_mode": self.low_ram_mode,
            "results_dir": str(self.results_dir),
        }

    def format_banner(self) -> str:
        return (
            f"[RUNTIME-AUTO] Профиль: {self.tier} | ОС: {self.os_name} | "
            f"Ускоритель: {self.gpu_name} (VRAM: {self.vram_total_gb:.1f} ГБ, FP16: {self.use_fp16}) | "
            f"RAM: {self.ram_total_gb:.1f} ГБ | Batch: {self.batch_size} | Workers: {self.num_workers}"
        )


RUNTIME_PROFILE = UniversalRuntimeProfile()
RUNTIME_PROFILE.apply_env_tuning()


def get_runtime_profile(base_dir: Path = None) -> UniversalRuntimeProfile:
    if base_dir is not None:
        prof = UniversalRuntimeProfile(base_dir=base_dir)
        prof.apply_env_tuning()
        return prof
    return RUNTIME_PROFILE


if __name__ == "__main__":
    print(RUNTIME_PROFILE.format_banner())
    print(json.dumps(RUNTIME_PROFILE.to_dict(), indent=2, ensure_ascii=False))
