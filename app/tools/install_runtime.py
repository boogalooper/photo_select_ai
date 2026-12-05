from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import os
import shutil
import subprocess
import sys


def pip_install(*args: str) -> int:
    """Install packages using the TLS mode selected in install.bat."""
    cmd = [sys.executable, "-m", "pip", "install"]
    if os.environ.get("PHOTOSELECT_PIP_INSECURE_PYPI") == "1":
        cmd += [
            "--index-url", "https://pypi.org/simple",
            "--trusted-host", "pypi.org",
            "--trusted-host", "files.pythonhosted.org",
        ]
    cmd.extend(args)
    return subprocess.call(cmd)


def installed(name):
    try:
        version(name)
        return True
    except PackageNotFoundError:
        return False


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def install_ort() -> int:
    gpu = has_nvidia()
    other = "onnxruntime" if gpu else "onnxruntime-gpu"
    # Both distributions own the same files. Repair the active wheel after
    # removing a conflicting distribution, even when its version is correct.
    repair = []
    if installed(other):
        rc = subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", other])
        if rc:
            return rc
        repair = ["--force-reinstall"]
    if gpu:
        print("NVIDIA GPU detected. Installing pinned CUDA 12.8 runtime for ONNX Runtime 1.26.0...")
        gpu_packages = (
            "onnxruntime-gpu==1.26.0",
            "nvidia-cuda-runtime-cu12==12.8.90",
            "nvidia-cuda-nvrtc-cu12==12.8.93",
            "nvidia-nvjitlink-cu12==12.8.93",
            "nvidia-cublas-cu12==12.8.5.5",
            "nvidia-cufft-cu12==11.3.3.83",
            "nvidia-curand-cu12==10.3.9.90",
            "nvidia-cudnn-cu12==9.24.0.43",
        )
        rc = pip_install("--no-deps", *gpu_packages[1:])
        if rc == 0:
            rc = pip_install("--no-deps", *repair, gpu_packages[0])
        if rc == 0:
            return 0
        print("GPU runtime installation failed; falling back to CPU ONNX Runtime 1.26.0.")
        if installed("onnxruntime-gpu"):
            rc = subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu"])
            if rc:
                return rc
    return pip_install("--no-deps", *repair, "onnxruntime==1.26.0")


def main() -> int:
    rc = install_ort()
    if rc != 0:
        return rc

    # InsightFace itself is installed without dependencies so pip cannot replace
    # our deliberately selected ONNX Runtime distribution.
    print("Installing InsightFace Python library (without replacing ONNX Runtime)...")
    return pip_install("--no-deps", "insightface==1.0.1")


if __name__ == "__main__":
    raise SystemExit(main())
