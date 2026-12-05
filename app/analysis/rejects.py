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


def assess_block(frames, mode, check_cancel, thresholds=None):
    limits = SHARPNESS_DEFAULTS | (thresholds or {})
    face_min = float(limits["face_sharpness"])
    eye_min = float(limits["eye_sharpness"])
    preview_min = float(limits["preview_sharpness"])
    # Compare expressions only against nearby reliable observations of the same identity.
    subjects = [[frame.primary_face] if mode == "portrait" and frame.primary_face else frame.faces
                for frame in frames]
    profiles = []
    for faces in subjects:
        vectors, values = [], []
        for f in faces:
            if f.descriptor and f.portrait_preference_reliable and f.detection_confidence >= .6:
                v = np.asarray(f.descriptor, dtype=float)
                norm = np.linalg.norm(v)
                if norm and (not vectors or v.shape == vectors[0].shape):
                    vectors.append(v/norm)
                    values.append(f.portrait_preference_score)
        profiles.append((np.asarray(vectors), values))
    for idx, (frame, faces) in enumerate(zip(frames, subjects)):
        check_cancel()
        reasons = []
        if not faces:
            if frame.preview_sharpness is not None and frame.preview_sharpness < preview_min and frame.technical >= .45:
                reasons.append("Очень низкая резкость всего кадра, лица не обнаружены")
        counts = Counter()
        defective = 0
        for f in faces:
            if f.detection_confidence < .55:
                continue
            defects = []
            if f.face_sharpness < face_min and (not f.landmarks_reliable or f.eye_sharpness < eye_min):
                defects.append("Нерезкое лицо")
            if f.landmarks_reliable and max(f.eye_open_left, f.eye_open_right) < .24:
                defects.append("Закрыты глаза")
            if f.head_pose_confidence >= .55 and (abs(f.head_yaw_deg) >= (72 if mode == "portrait" else 53)
                                                  or abs(f.head_pitch_deg) >= 48):
                defects.append("Сильный поворот головы")
            if (f.landmarks_reliable and f.expression < .62 and f.portrait_preference_reliable
                    and f.portrait_preference_score < .42 and f.descriptor):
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
                if len(peers) >= 2 and median(peers)-f.portrait_preference_score >= .16:
                    defects.append("Неудачное выражение относительно дублей")
            counts.update(defects)
            defective += bool(defects)
        needed = 1 if mode == "portrait" else max(1, math.ceil(.4*len(faces)))
        if defective >= needed:
            reasons.extend(f"{reason} ({n} из {len(faces)})" for reason,n in counts.items())
        frame.reject_reason = "; ".join(reasons)
