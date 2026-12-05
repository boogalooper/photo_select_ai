from __future__ import annotations

import cv2
import numpy as np


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def technical_quality(rgb: np.ndarray) -> float:
    if rgb.size == 0:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean = float(gray.mean()) / 255.0
    std = float(gray.std()) / 64.0
    exposure = 1.0 - min(1.0, abs(mean - 0.50) / 0.50)
    clipped_black = float(np.mean(gray <= 3))
    clipped_white = float(np.mean(gray >= 252))
    clipping = clamp01(1.0 - (clipped_black + clipped_white) * 3.0)
    contrast = clamp01(std)
    return clamp01(0.45 * exposure + 0.30 * clipping + 0.25 * contrast)


def sharpness_score(rgb: np.ndarray) -> float:
    if rgb.size == 0 or min(rgb.shape[:2]) < 3:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Soft saturation; robust across resized previews.
    return clamp01(variance / (variance + 180.0))



def reject_face_measurements(rgb: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
    """Size-normalized sharpness and central-face luminance, independent of ranking.

    Never upscale small faces. Use a central ellipse to reduce hair/background
    influence; this is a preview-based exposure heuristic, not a RAW clipping test.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < 48:
        return None, None, None, None
    normalized = None
    if min(h, w) >= 96:
        scale = 96 / min(h, w)
        resized = cv2.resize(rgb, (max(96, round(w * scale)), max(96, round(h * scale))),
                             interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        normalized = sharpness_score(resized)
    # Downsample only large crops for low-cost, stable exposure measurements.
    step = max(1, min(h, w) // 128)
    gray = cv2.cvtColor(rgb[::step, ::step], cv2.COLOR_RGB2GRAY)
    gh, gw = gray.shape
    yy, xx = np.ogrid[:gh, :gw]
    mask = ((xx + .5 - gw * .5) / (gw * .32)) ** 2 + ((yy + .5 - gh * .53) / (gh * .34)) ** 2 <= 1
    values = gray[mask]
    return (normalized, float(values.mean()) / 255, float(np.mean(values >= 250)),
            float(np.mean(values <= 20)))
