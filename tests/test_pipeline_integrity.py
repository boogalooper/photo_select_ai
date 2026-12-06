"""Exercise the real scheduler, series logic, SQLite and XMP without model weights."""
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from PIL import Image
from app.core import pipeline as core, scanner
from app.core.config import load_config
from app.core.pipeline import AnalysisPipeline, AnalysisIncompleteError, CancelledError
from app.gui.main_window import MainWindow
import test_selection_regressions as fixtures
import tkinter as tk


class JobTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.folder = root / "photos"
        self.folder.mkdir()
        for i in range(1, 8):
            Image.new("RGB", (96, 64), (100+i, 50, 180)).save(self.folder / f"IMG_{i:04}.jpg")
        stack.enter_context(patch.object(core, "ROOT", root))
        stack.enter_context(patch.object(scanner, "_DEFAULT_CACHE_PATH", root / "times.json"))
        self.cfg = load_config()
        self.cfg["runtime"].update(cpu_workers=3, cleanup_temp_on_start=False, cleanup_temp_on_exit=False,
                                   choose_best=True, mark_rejects=False, assessment_cache_enabled=True)
        self.cfg["group"].update(min_people=4, camera_attention_enabled=True)
        self.calls = []
        def pool(config, label, **kwargs):
            def analyze(photo, rgb):
                self.calls.append((label, photo.path.name))
                frame = fixtures.ForcedYellowTests._frame(photo.sequence_number, .9)
                frame.photo = photo
                if config['runtime']['mode'] == 'portrait':
                    frame.faces = frame.faces[:1]
                    frame.faces[0].center = (.5,.5)
                return frame
            analyzer = SimpleNamespace(mode=config['runtime']['mode'], config=config,
                backend_name="test", model_root=root/"models"/"insightface",
                providers=["CPUExecutionProvider"], analyze=analyze, close=lambda: None)
            return [analyzer], 'test'
        stack.enter_context(patch.object(AnalysisPipeline, '_create_analyzer_pool', side_effect=pool))

    def check_mode(self, mode):
        self.cfg["runtime"]["mode"] = mode
        def run():
            stats, selections = AnalysisPipeline(self.cfg).run(self.folder)
            self.assertEqual(stats.files_analyzed, 7)
            self.assertTrue(any(s.label_role == 'red' for s in selections))
            return [(s.photo.path.name, s.label_role) for s in selections]
        expected = run()
        self.calls.clear()
        self.assertEqual(run(), expected)
        # JPEG label updates can change the size of selected images only.
        self.assertLess(sum(label == "Основной анализ" for label, name in self.calls), 7)
        self.calls.clear()
        self.assertEqual(run(), expected)
        self.assertEqual(self.calls, [])

    def test_group(self):
        self.check_mode("group")

    def test_portrait(self):
        self.check_mode("portrait")

    def test_missing_result_cannot_commit(self):
        p = AnalysisPipeline(self.cfg)
        with patch.object(p, "_iter_analyzed_frames", return_value=iter(())), patch.object(p, "_apply_metadata_changes") as commit:
            with self.assertRaises(AnalysisIncompleteError):
                p.run(self.folder)
            commit.assert_not_called()

    def test_parallel_lanes_keep_identity(self):
        p = AnalysisPipeline(self.cfg)
        p._gpu_backend_active = True
        p._load_preview_with_pair_fallback = lambda path, *_: path
        jobs = [(n, SimpleNamespace(path=n)) for n in range(30)]
        def finish(photo, rgb, detection):
            if rgb == 8:
                raise ValueError("frame 8")
            return (photo.path, rgb, detection)
        lanes = [SimpleNamespace(detect_faces=lambda rgb: rgb, finish_faces=finish) for _ in range(3)]
        rows = sorted(p._analyze_uncached(jobs, lanes, 2048, True))
        self.assertEqual([n for n, _, _ in rows], list(range(30)))
        for n, result, error in rows:
            if n == 8:
                self.assertIsInstance(error, ValueError)
            else:
                self.assertIsNone(error)
                self.assertEqual(result, (n, n, n))

    def test_reject_only_preserves_selected_jpeg(self):
        self.cfg["runtime"].update(choose_best=False, mark_rejects=True, mode="portrait")
        from app.xmp.writer import XmpWriter
        from app.core.models import PhotoFile
        from datetime import datetime
        first = self.folder / "IMG_0001.jpg"
        photo = PhotoFile(first, datetime.now(), 1, ".jpg")
        XmpWriter(self.cfg).write(photo, "red")
        before = first.read_bytes()
        def reject_all(block, *_):
            for frame in block:
                frame.reject_reason = "test"
        with patch.object(core, "assess_block", side_effect=reject_all):
            stats, selections = AnalysisPipeline(self.cfg).run(self.folder)
        self.assertEqual(selections, [])
        self.assertEqual(stats.rejects_marked, 6)
        self.assertEqual(stats.labels_preserved_selected, 1)
        self.assertEqual(first.read_bytes(), before)

    def test_reversed_completion(self):
        p = AnalysisPipeline(self.cfg)
        gate = threading.Event()
        def load(i, *_):
            if i == 0:
                self.assertTrue(gate.wait(3))
            return i
        p._load_preview_with_pair_fallback = load
        it = p._iter_loaded_previews([(i, i) for i in range(50)], 200, True)
        first = next(it)
        gate.set()
        self.assertNotEqual(first[0], 0)
        self.assertEqual(sorted([first] + list(it)), [(i,i,None) for i in range(50)])


class SafetyTests(unittest.TestCase):
    def test_pool_cancel_releases_existing_sessions(self):
        p = AnalysisPipeline(load_config())
        a = Mock(providers=["CUDAExecutionProvider"])
        def create(*args, **kwargs):
            p.cancel_event.set()
            return a, 'test'
        with patch.object(p, "_parallel_face_workers", return_value=2), patch.object(core, "create_face_analyzer", side_effect=create):
            with self.assertRaises(CancelledError):
                p._create_analyzer_pool(p.config, "test")
        a.close.assert_called_once()

    def test_close_waits_for_completion(self):
        ui = Mock()
        ui.worker = object()
        MainWindow._finish_close(ui)
        ui.destroy.assert_not_called()
        ui.after.assert_called_once()
        ui.worker = None
        MainWindow._finish_close(ui)
        ui.destroy.assert_called_once()

    def test_empty_disabled_number(self):
        value = Mock()
        value.get.side_effect = tk.TclError('empty')
        ui = SimpleNamespace(_inactive_numbers={id(value)}, _last_numbers={id(value): 3})
        self.assertEqual(MainWindow._number(ui, value), 3)
        ui._inactive_numbers.clear()
        with self.assertRaises(tk.TclError):
            MainWindow._number(ui, value)
