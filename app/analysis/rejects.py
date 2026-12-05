"""Conservative frame-level rejection, independent of relative RED ranking."""
from collections import Counter
import math
from statistics import median

import numpy as np


SHARPNESS_DEFAULTS = {
    "face_sharpness": 0.18,
    "eye_sharpness": 0.25,
    "preview_sharpness": 0.045,
}
REJECT_OPTIONS_DEFAULTS = {
    "sharpness_enabled": True,
    "size_normalization_enabled": False,
    "relative_sharpness_enabled": False,
    "relative_sharpness_drop": 0.40,
    "closed_eyes_enabled": True,
    "closed_eyes_threshold": 0.24,
    "head_turn_enabled": True,
    "portrait_yaw_deg": 72.0,
    "group_yaw_deg": 53.0,
    "pitch_deg": 48.0,
    "expression_enabled": True,
    "expression_preset": "standard",
    "overexposure_enabled": False,
    "underexposure_enabled": False,
    "exposure_preset": "obvious",
    "group_defective_fraction": 0.40,
}
# Geometry limit, preference limit, minimum advantage of neighbouring takes.
EXPRESSION_PRESETS = {
    "obvious": (.54, .35, .22),
    "standard": (.62, .42, .16),
    "strict": (.70, .49, .12),
}
# Highlight fraction, minimum mean; shadow fraction, maximum mean.
EXPOSURE_PRESETS = {
    "obvious": (.40, .80, .55, .16),
    "standard": (.25, .75, .40, .20),
    "strict": (.15, .70, .30, .24),
}
REJECT_RANGES = {
    "face_sharpness": (0, 1), "eye_sharpness": (0, 1), "preview_sharpness": (0, 1),
    "relative_sharpness_drop": (.10, .90), "closed_eyes_threshold": (.01, .95),
    "portrait_yaw_deg": (1, 90), "group_yaw_deg": (1, 90), "pitch_deg": (1, 90),
    "group_defective_fraction": (.01, 1),
}


def reject_settings(overrides=None, *, tolerant=False):
    """Validate CLI/config input; UI migration may recover invalid individual values."""
    defaults = SHARPNESS_DEFAULTS | REJECT_OPTIONS_DEFAULTS
    supplied = overrides if overrides is not None else {}
    if not isinstance(supplied, dict):
        if tolerant:
            return defaults
        raise ValueError("Настройки брака должны быть объектом JSON")
    result = dict(defaults)
    for key, default in defaults.items():
        value = supplied.get(key, default)
        try:
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ValueError(key)
            elif key in REJECT_RANGES:
                if isinstance(value, bool):
                    raise ValueError(key)
                value = float(value)
                lo, hi = REJECT_RANGES[key]
                if not math.isfinite(value) or not lo <= value <= hi:
                    raise ValueError(key)
            elif key == "expression_preset" and value not in EXPRESSION_PRESETS:
                raise ValueError(key)
            elif key == "exposure_preset" and value not in EXPOSURE_PRESETS:
                raise ValueError(key)
        except (ValueError, TypeError, OverflowError):
            if not tolerant:
                raise ValueError(f"Некорректная настройка брака: {key}") from None
            continue
        result[key] = value
    return result


def _relative_profile(faces):
    vectors, reliable_faces = [], []
    for f in faces:
        if not f.descriptor or f.detection_confidence < .6:
            continue
        v = np.asarray(f.descriptor, dtype=float)
        norm = np.linalg.norm(v)
        if norm > 0 and np.isfinite(norm) and (not vectors or v.shape == vectors[0].shape):
            vectors.append(v / norm)
            reliable_faces.append(f)
    return np.asarray(vectors), reliable_faces


def _unique_match(v, profile):
    matrix, faces = profile
    if not faces or matrix.shape[1] != len(v):
        return None
    sims = matrix @ v
    order = np.argsort(sims)
    k = order[-1]
    if sims[k] >= .72 and (len(order) == 1 or sims[k] - sims[order[-2]] >= .04):
        return faces[k]
    return None


def _comparable(a, b):
    aw, ah = a.bbox[2] - a.bbox[0], a.bbox[3] - a.bbox[1]
    bw, bh = b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]
    if min(aw, ah, bw, bh) < 48 or not (.8 <= bw / aw <= 1.25 and .8 <= bh / ah <= 1.25):
        return False
    if not (a.landmarks_reliable and b.landmarks_reliable and min(a.head_pose_confidence, b.head_pose_confidence) >= .55):
        return False
    return (abs(a.head_yaw_deg - b.head_yaw_deg) <= 15 and
            abs(a.head_pitch_deg - b.head_pitch_deg) <= 15 and
            min(a.eye_open_left, a.eye_open_right, b.eye_open_left, b.eye_open_right) >= .4)


def _relative_blur(f, idx, profiles, limits):
    if not f.descriptor or f.detection_confidence < .6:
        return False
    v = np.asarray(f.descriptor, dtype=float)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm <= 0:
        return False
    v /= norm
    peers = []
    for j in range(max(0, idx-4), min(len(profiles), idx+5)):
        if j == idx:
            continue
        peer = _unique_match(v, profiles[j])
        if peer is None or not _comparable(f, peer):
            continue
        p = np.asarray(peer.descriptor, dtype=float)
        if _unique_match(p / np.linalg.norm(p), profiles[idx]) is not f:
            continue
        # Do not use absolutely blurry takes as a sharp reference.
        if peer.face_sharpness >= limits["face_sharpness"] and peer.eye_sharpness >= limits["eye_sharpness"]:
            peers.append(peer)
    if len(peers) < 2:
        return False
    ratio = 1 - limits["relative_sharpness_drop"]
    return (f.face_sharpness < ratio * median(p.face_sharpness for p in peers) and
            f.eye_sharpness < ratio * median(p.eye_sharpness for p in peers))


def assess_block(frames, mode, check_cancel, thresholds=None):
    limits = reject_settings(thresholds)
    face_min = limits["face_sharpness"]
    eye_min = limits["eye_sharpness"]
    preview_min = limits["preview_sharpness"]
    expr_max, pref_max, pref_delta = EXPRESSION_PRESETS[limits["expression_preset"]]
    white_min, bright_mean, black_min, dark_mean = EXPOSURE_PRESETS[limits["exposure_preset"]]
    sharpness = limits["sharpness_enabled"]
    relative = sharpness and limits["relative_sharpness_enabled"]
    # Preserve the 0.8 expression comparison exactly at the default preset.
    subjects = [[frame.primary_face] if mode == "portrait" and frame.primary_face else frame.faces
                for frame in frames]
    profiles = []
    relative_profiles = []
    for faces in subjects:
        check_cancel()
        if limits["expression_enabled"]:
            vectors, values = [], []
            for f in faces:
                if f.descriptor and f.portrait_preference_reliable and f.detection_confidence >= .6:
                    v = np.asarray(f.descriptor, dtype=float)
                    norm = np.linalg.norm(v)
                    if norm and (not vectors or v.shape == vectors[0].shape):
                        vectors.append(v/norm)
                        values.append(f.portrait_preference_score)
            profiles.append((np.asarray(vectors), values))
        if relative:
            relative_profiles.append(_relative_profile(faces))
    for idx, (frame, faces) in enumerate(zip(frames, subjects)):
        check_cancel()
        reasons = []
        if sharpness and not faces:
            if frame.preview_sharpness is not None and frame.preview_sharpness < preview_min and frame.technical >= .45:
                reasons.append("Очень низкая резкость всего кадра, лица не обнаружены")
        counts = Counter()
        defective = 0
        for f in faces:
            if f.detection_confidence < .55:
                continue
            defects = []
            face_score = f.face_sharpness
            if sharpness and limits["size_normalization_enabled"] and f.normalized_face_sharpness is not None:
                # Conservative secondary measurement: never reject a face only
                # because resampling lowered its measured sharpness.
                face_score = max(face_score, f.normalized_face_sharpness)
            if sharpness and face_score < face_min and (not f.landmarks_reliable or f.eye_sharpness < eye_min):
                defects.append("Нерезкое лицо")
            elif relative and _relative_blur(f, idx, relative_profiles, limits):
                defects.append("Нерезкое лицо относительно дублей")
            if limits["closed_eyes_enabled"] and f.landmarks_reliable and max(f.eye_open_left, f.eye_open_right) < limits["closed_eyes_threshold"]:
                defects.append("Закрыты глаза")
            if limits["head_turn_enabled"] and f.head_pose_confidence >= .55 and (
                    abs(f.head_yaw_deg) >= limits["portrait_yaw_deg" if mode == "portrait" else "group_yaw_deg"]
                    or abs(f.head_pitch_deg) >= limits["pitch_deg"]):
                defects.append("Сильный поворот головы")
            if (limits["expression_enabled"] and f.landmarks_reliable and f.expression < expr_max
                    and f.portrait_preference_reliable and f.portrait_preference_score < pref_max and f.descriptor):
                v = np.asarray(f.descriptor, dtype=float)
                v = v / max(np.linalg.norm(v), 1e-12)
                peers = []
                for j in range(max(0, idx-4), min(len(frames), idx+5)):
                    matrix, scores = profiles[j]
                    if j == idx or not scores or matrix.shape[1] != len(v):
                        continue
                    sims = matrix @ v
                    order = np.argsort(sims)
                    k = order[-1]
                    if sims[k] >= .72 and (len(order)==1 or sims[k]-sims[order[-2]] >= .04):
                        peers.append(scores[k])
                if len(peers) >= 2 and median(peers)-f.portrait_preference_score >= pref_delta:
                    defects.append("Неудачное выражение относительно дублей")
            if f.exposure_mean is not None:
                if (limits["overexposure_enabled"] and f.exposure_white_fraction is not None
                        and f.exposure_mean >= bright_mean and f.exposure_white_fraction >= white_min):
                    defects.append("Пересвет лица")
                if (limits["underexposure_enabled"] and f.exposure_black_fraction is not None
                        and f.exposure_mean <= dark_mean and f.exposure_black_fraction >= black_min):
                    defects.append("Недодержка лица")
            counts.update(defects)
            defective += bool(defects)
        needed = 1 if mode == "portrait" else max(1, math.ceil(limits["group_defective_fraction"]*len(faces) - 1e-12))
        if defective >= needed:
            reasons.extend(f"{reason} ({n} из {len(faces)})" for reason,n in counts.items())
        frame.reject_reason = "; ".join(reasons)
