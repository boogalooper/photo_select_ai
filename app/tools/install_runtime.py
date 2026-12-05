from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys

_BOOT_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOT_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOT_ROOT))
from app.utils.nvidia import query_nvidia

ORT_VERSION = '1.26.0'
GPU_PACKAGES = (
    'nvidia-cuda-runtime-cu12==12.8.90',
    'nvidia-cuda-nvrtc-cu12==12.8.93',
    'nvidia-nvjitlink-cu12==12.8.93',
    'nvidia-cublas-cu12==12.8.5.5',
    'nvidia-cufft-cu12==11.3.3.83',
    'nvidia-curand-cu12==10.3.9.90',
    'nvidia-cudnn-cu12==9.24.0.43',
)


def pip_install(*args: str) -> int:
    cmd = [sys.executable, '-m', 'pip', 'install']
    if os.environ.get('PHOTOSELECT_PIP_INSECURE_PYPI') == '1':
        cmd += ['--index-url', 'https://pypi.org/simple', '--trusted-host', 'pypi.org',
                '--trusted-host', 'files.pythonhosted.org']
    return subprocess.call(cmd + list(args))


def installed(name: str) -> bool:
    try:
        version(name)
        return True
    except PackageNotFoundError:
        return False


def installed_kind() -> str:
    cpu, cuda = installed('onnxruntime'), installed('onnxruntime-gpu')
    if cpu == cuda:
        raise RuntimeError('Exactly one ONNX Runtime distribution must be installed.')
    return 'cuda' if cuda else 'cpu'


def uninstall(*names: str) -> int:
    names = [name for name in names if installed(name)]
    return subprocess.call([sys.executable, '-m', 'pip', 'uninstall', '-y', *names]) if names else 0


def install_cpu(*, repair: bool = False) -> int:
    # The ORT distributions share files: always repair after removing GPU ORT.
    conflict = installed('onnxruntime-gpu')
    rc = uninstall('onnxruntime-gpu')
    if rc:
        return rc
    flags = ['--force-reinstall'] if repair or conflict else []
    rc = pip_install('--no-deps', *flags, f'onnxruntime=={ORT_VERSION}')
    if rc:
        return rc
    # Remove only the pinned CUDA components owned by this private runtime.
    rc = uninstall(*(p.split('==')[0] for p in GPU_PACKAGES))
    if not rc:
        print('CPU runtime installed. NVIDIA CUDA components are not required.')
    return rc


def install_ort(mode: str = 'auto') -> int:
    gpu = query_nvidia() if mode == 'auto' else None
    if not gpu:
        print('CPU mode selected.' if mode == 'cpu' else 'No working NVIDIA driver detected. Installing CPU runtime.')
        return install_cpu()
    print(f'NVIDIA detected: {gpu}. Installing pinned CUDA 12.8 runtime...')
    conflict = installed('onnxruntime')
    rc = uninstall('onnxruntime')
    if rc:
        return rc
    flags = ['--force-reinstall'] if conflict else []
    rc = pip_install('--no-deps', *GPU_PACKAGES)
    if rc == 0:
        rc = pip_install('--no-deps', *flags, f'onnxruntime-gpu=={ORT_VERSION}')
    if rc == 0:
        return 0
    print('GPU runtime installation failed; falling back to CPU ONNX Runtime.')
    return install_cpu(repair=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('auto', 'cpu'), default='auto')
    parser.add_argument('--installed-kind', action='store_true')
    args = parser.parse_args()
    if args.installed_kind:
        try:
            print(installed_kind())
            return 0
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
    rc = install_ort(args.mode)
    if rc:
        return rc
    print('Installing InsightFace Python library (without replacing ONNX Runtime)...')
    return pip_install('--no-deps', 'insightface==1.0.1')


if __name__ == '__main__':
    raise SystemExit(main())
