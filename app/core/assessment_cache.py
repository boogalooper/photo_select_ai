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


def trim_cache(folder, limit_mb):
    """Enforce a soft combined limit after the last cache connection closes."""
    if not limit_mb:
        return None
    db = folder / "frame_assessments.sqlite3"
    exif = folder / "capture_times.json"
    limit = int(limit_mb) * 1024**2

    def size(path):
        return path.stat().st_size if path.exists() else 0

    def total():
        return sum(size(p) for p in (db, exif, db.with_name(db.name+"-wal"), db.with_name(db.name+"-shm")))

    try:
        before = total()
        if before <= limit:
            return None
        # Leave headroom so the next small job won't trigger another VACUUM.
        target = int(limit * 0.85)
        if size(exif) > target // 4:
            from app.core.scanner import _load_cache, _save_cache
            entries = _load_cache(exif)
            if entries:
                keep = int(len(entries) * (target // 5) / size(exif))
                keys = list(entries)
                _save_cache(exif, {k: entries[k] for k in keys[len(keys)-keep:]})
        budget = max(0, target - size(exif))
        if size(db) > budget:
            from contextlib import closing
            with closing(sqlite3.connect(db, timeout=1, isolation_level=None)) as conn:
                if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    raise sqlite3.OperationalError("cache busy")
                for _ in range(4):
                    if size(db) <= budget:
                        break
                    conn.execute("BEGIN IMMEDIATE")
                    count = conn.execute("SELECT count(*) FROM frames").fetchone()[0]
                    if not count:
                        conn.commit()
                        conn.execute("VACUUM")
                        break
                    # INSERT OR REPLACE allocates a new rowid on each rewrite.
                    remove = max(1, count - int(count * budget / size(db)))
                    conn.execute("DELETE FROM frames WHERE rowid IN "
                                 "(SELECT rowid FROM frames ORDER BY rowid LIMIT ?)", (remove,))
                    conn.commit()
                    conn.execute("VACUUM")
                    if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                        raise sqlite3.OperationalError("cache busy")
        after = total()
        if after > limit:
            return "Кэш пока превышает лимит. Повторная проверка после следующего задания."
        return f"Автоочистка кэша: {before / 1024**2:.1f} → {after / 1024**2:.1f} МБ."
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        log.warning("Cache maintenance deferred: %s", exc)
        return "Автоочистка кэша отложена до следующего задания."
