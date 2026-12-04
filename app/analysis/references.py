"""Choose representative recognition embeddings from one person's observations."""
import numpy as np


def reference_vectors(faces, limit=5):
    faces = [f for f in faces if f.descriptor and f.detection_confidence >= 0.50]
    if not faces:
        return []
    width = len(faces[0].descriptor)
    faces = [f for f in faces if len(f.descriptor) == width]
    vectors = np.asarray([f.descriptor for f in faces], dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-8)
    vectors = vectors[valid] / norms[valid, None]
    faces = [f for f, ok in zip(faces, valid) if ok]
    if not faces:
        return []
    center = np.median(vectors, axis=0)
    norm = np.linalg.norm(center)
    if norm < 1e-8:
        return []
    support = vectors @ (center / norm)
    pool = [i for i, score in enumerate(support) if score >= 0.72]
    if len(pool) <= len(faces) // 2:
        return []
    quality = [0.5*f.detection_confidence + 0.3*f.quality + 0.2*f.face_sharpness for f in faces]
    first = max(pool, key=lambda i: support[i] + 0.25*quality[i])
    selected = [first]
    pool = [i for i in pool if i != first and vectors[i] @ vectors[first] >= 0.65]
    while pool and len(selected) < limit:
        def priority(i):
            novelty = 1 - max(vectors[i] @ vectors[j] for j in selected)
            return quality[i] + 0.8*novelty
        choice = max(pool, key=priority)
        selected.append(choice)
        pool.remove(choice)
    return vectors[selected].tolist()
