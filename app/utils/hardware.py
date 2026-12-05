from __future__ import annotations

import os
import platform
from dataclasses import dataclass

import psutil
from app.utils.nvidia import query_nvidia


@dataclass(slots=True)
class HardwareInfo:
    cpu: str
    logical_cpus: int
    ram_gb: float
    gpu: str | None
    onnx_providers: list[str]

    @property
    def cuda_candidate(self) -> bool:
        return bool(self.gpu and "CUDAExecutionProvider" in self.onnx_providers)

    @property
    def summary(self) -> str:
        gpu = self.gpu or "GPU not detected"
        return f"CPU {self.logical_cpus} threads | RAM {self.ram_gb:.1f} GB | {gpu}"


def detect_hardware() -> HardwareInfo:
    gpu = query_nvidia()

    providers: list[str] = []
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
    except Exception:
        pass

    return HardwareInfo(
        cpu=platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "Unknown CPU"),
        logical_cpus=os.cpu_count() or 1,
        ram_gb=psutil.virtual_memory().total / (1024**3),
        gpu=gpu,
        onnx_providers=providers,
    )
