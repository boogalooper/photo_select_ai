"""Persistent cache of independent, full-frame measurements."""
import hashlib
import json
import logging
import sqlite3
import zlib
from dataclasses import fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from app.core.models import FaceAssessment, FrameAssessment

log = logging.getLogger("photo_select_ai")


def stamp(path):
    if path is None:
        return None
    path = Path(path).resolve()
    st = path.stat()
    return str(path), st.st_size, st.st_mtime_ns


def signature(analyzer, edge, half):
    config = analyzer.config
    root = analyzer.model_root.parent
    models = [stamp(p) for p in sorted(root.rglob("*")) if p.is_file()]
    mode = analyzer.mode
    preference = {k: v for k, v in config.get(mode, {}).items()
                  if k.startswith("portrait_preference_") and k in {
                      "portrait_preference_enabled", "portrait_preference_min_face_px",
                      "portrait_preference_crop_padding", "portrait_preference_raw_min",
                      "portrait_preference_raw_max"}}
    geometry = {k: v for k, v in config.get("group", {}).items()
                if k.startswith(("eye_state_", "camera_attention_")) or k == "min_track_face_fraction"}
    packages = {}
    for package in ("onnxruntime", "onnxruntime-gpu", "insightface", "opencv-python",
                    "opencv-python-headless", "numpy", "pillow", "rawpy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    payload = [3, mode, edge, half, analyzer.backend_name, config["analysis"],
               geometry, preference, packages, models]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class AssessmentCache:
    def __init__(self, path):
        self.db = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, timeout=1, isolation_level=None)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS frames "
                            "(profile TEXT, path TEXT, stamp TEXT, data BLOB, PRIMARY KEY(profile,path))")
        except (OSError, sqlite3.Error) as exc:
            self.disable(exc)

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def disable(self, exc):
        log.warning("Assessment cache unavailable: %s", exc)
        self.close()

    def read(self, profile, photo, key):
        if not self.db or key is None:
            return None
        try:
            row = self.db.execute("SELECT data FROM frames WHERE profile=? AND path=? AND stamp=?",
                                  (profile, str(photo.path), key)).fetchone()
            if row:
                technical, sharpness, records = json.loads(zlib.decompress(row[0]))
                faces = []
                for item in records:
                    item["bbox"] = tuple(item["bbox"])
                    item["center"] = tuple(item["center"])
                    faces.append(FaceAssessment(**item))
                return FrameAssessment(photo, faces, technical, preview_sharpness=sharpness)
        except sqlite3.Error as exc:
            self.disable(exc)
        except (TypeError, ValueError, KeyError, zlib.error):
            log.warning("Ignoring invalid cache entry for %s", photo.path)
        return None

    def write(self, profile, frame, key):
        if not self.db or key is None or frame.error:
            return
        records = [{f.name: getattr(face, f.name) for f in fields(face)} for face in frame.faces]
        try:
            data = zlib.compress(json.dumps([frame.technical, frame.preview_sharpness, records], allow_nan=False).encode(), 1)
            self.db.execute("INSERT OR REPLACE INTO frames VALUES (?,?,?,?)",
                            (profile, str(frame.photo.path), key, data))
        except sqlite3.Error as exc:
            self.disable(exc)
        except (ValueError, TypeError):
            log.warning("Skipping non-serializable assessment for %s", frame.photo.path)


def input_key(path, fallback):
    try:
        return json.dumps([stamp(path), stamp(fallback)])
    except OSError:
        return None
