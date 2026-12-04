"""Recover an isolated miss only when both neighbours confirm identity."""
from math import hypot, sqrt
from app.analysis.matching import cosine_similarity


def unique_match(ref, faces):
    scores = sorted(((cosine_similarity(ref.descriptor, f.descriptor), i)
                     for i, f in enumerate(faces)), reverse=True)
    if not scores or scores[0][0] < 0.70:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.04:
        return None
    return faces[scores[0][1]]


def targets(left, middle, right, mode):
    if len(middle.faces) >= min(len(left.faces), len(right.faces)):
        return []
    if mode == 'portrait' and middle.faces:
        return []
    found = []
    for a in left.faces if mode == 'group' else [left.primary_face]:
        b = unique_match(a, right.faces)
        if b is None or unique_match(b, left.faces) is not a:
            continue
        if mode == 'portrait' and b is not right.primary_face:
            continue
        if min(a.detection_confidence, b.detection_confidence) < 0.5:
            continue
        if hypot(a.center[0]-b.center[0], a.center[1]-b.center[1]) > 0.12:
            continue
        if any(cosine_similarity(f.descriptor, ref.descriptor) >= 0.60
               for f in middle.faces for ref in (a, b)):
            continue
        found.append((a, b))
    return found


def recover(frame, rgb, analyzer, refs, min_fraction):
    a, b = refs
    h, w = rgb.shape[:2]
    cx = (a.center[0]+b.center[0])*w/2
    cy = (a.center[1]+b.center[1])*h/2
    radius = max(32, 1.8*sqrt(max(a.size_fraction, b.size_fraction)*w*h))
    x, y = max(0, int(cx-radius)), max(0, int(cy-radius))
    crop = rgb[y:min(h, int(cy+radius+1)), x:min(w, int(cx+radius+1))]
    faces = analyzer.analyze(frame.photo, crop, origin=(x, y), full_shape=rgb.shape).faces
    face = unique_match(a, faces)
    if face is None or unique_match(b, faces) is not face or face.detection_confidence < 0.5:
        return False
    l, t, r, d = face.bbox
    l, t, r, d = l+x, t+y, r+x, d+y
    area = (r-l)*(d-t)
    if area < min_fraction*w*h:
        return False
    for other in frame.faces:
        ol, ot, oright, ob = other.bbox
        overlap = max(0, min(r, oright)-max(l, ol))*max(0, min(d, ob)-max(t, ot))
        if overlap > 0.45*min(area, (oright-ol)*(ob-ot)):
            return False
    face.bbox = (l, t, r, d)
    face.center = ((l+r)/(2*w), (t+d)/(2*h))
    face.size_fraction = area/(w*h)
    frame.faces.append(face)
    return True
