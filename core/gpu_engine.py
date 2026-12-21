import gc
import time
from contextlib import contextmanager
import torch


class GPUEngine:
    def __init__(self, prefer_fp16: bool = True):
        self.has_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda:0" if self.has_cuda else "cpu")
        self.use_fp16 = bool(self.has_cuda and prefer_fp16)
        self.dtype = torch.float16 if self.use_fp16 else torch.float32

    def status_summary(self) -> str:
        if not self.has_cuda:
            return "CPU Fallback (FP32)"
        name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        used_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
        prec = "FP16" if self.use_fp16 else "FP32"
        return f"{name} | {used_gb:.2f}/{total_gb:.1f} GB VRAM | {prec}"

    def clear_vram(self):
        gc.collect()
        if self.has_cuda:
            torch.cuda.empty_cache()

    @contextmanager
    def benchmark(self, task_name: str):
        if self.has_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if self.has_cuda:
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"[GPU-Engine] {task_name}: {dt:.1f} ms ({self.status_summary()})")