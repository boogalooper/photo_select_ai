"""Lightweight NVIDIA detection, also usable before dependencies are installed."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess


def query_nvidia() -> str | None:
    candidates = [shutil.which('nvidia-smi')]
    if os.name == 'nt':
        for base, relative in (
            (os.environ.get('SystemRoot'), 'System32/nvidia-smi.exe'),
            (os.environ.get('ProgramW6432') or os.environ.get('ProgramFiles'),
             'NVIDIA Corporation/NVSMI/nvidia-smi.exe'),
        ):
            if base:
                path = Path(base) / relative
                if path.is_file():
                    candidates.append(str(path))
    for exe in dict.fromkeys(p for p in candidates if p):
        try:
            result = subprocess.run(
                [exe, '--query-gpu=name,driver_version', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, errors='replace', timeout=5,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode != 0:
            continue
        for line in result.stdout.splitlines():
            name, sep, driver = line.rpartition(',')
            name, driver = name.strip(), driver.strip()
            if sep and name and name.lower() not in {'n/a', '[n/a]', 'unknown'} and re.fullmatch(r'\d+(?:\.\d+)+', driver):
                return f'{name}, driver {driver}'
    return None
