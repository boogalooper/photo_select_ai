import sys
from types import SimpleNamespace
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from app.core.config import load_config, merged_config
from app.core.models import PhotoFile, RunStats
try:
    import exifread
except ModuleNotFoundError:
    sys.modules.setdefault("exifread", SimpleNamespace())
from app.core.pipeline import AnalysisPipeline, AnalysisIncompleteError, CancelledError
from app.xmp.writer import XmpWriter


class ExistingLabelPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def photo(self, name):
        path = self.root / name
        if path.suffix == '.jpg':
            Image.new('RGB', (12, 12), 'white').save(path)
        else:
            path.touch()
        return PhotoFile(path, datetime(2026, 1, 1), 1, path.suffix)

    def pipeline(self, policy='preserve', choose=True, reject=True):
        config = merged_config(load_config(), {'xmp': {'existing_label_policy': policy},
                                               'runtime': {'choose_best': choose, 'mark_rejects': reject}})
        return AnalysisPipeline(config), XmpWriter(config)

    def side(self, photo, label):
        sidecar = photo.path.with_suffix('.xmp')
        sidecar.write_text('<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
            f'xmp:Label="{label}" xmp:Rating="5"/></rdf:RDF></x:xmpmeta>', encoding='utf-8')
        return sidecar

    def apply(self, pipe, writer, photos, assignments):
        plan = {pipe._metadata_resource_key(photo): role for photo, role in assignments}
        stats = RunStats()
        pipe._apply_metadata_changes(photos, writer, [], stats, plan)
        return stats, plan

    def test_preserve_all_labels_and_fill_only_unlabelled(self):
        pipe, writer = self.pipeline()
        photos = [self.photo(f'IMG_{i}.nef') for i in range(6)]
        existing = [self.side(photo, label) for photo, label in zip(photos, ['Select', 'Second', 'Review', 'Green'])]
        snapshots = [p.read_bytes() for p in existing]
        stats, plan = self.apply(pipe, writer, photos, [(photos[0], 'yellow'), (photos[2], 'red'),
                                                        (photos[3], 'reject'), (photos[4], 'red')])
        self.assertEqual([p.read_bytes() for p in existing], snapshots)
        self.assertEqual(stats.labels_preserved_selected, 3)
        self.assertEqual(stats.labels_cleared_before_run, 0)
        self.assertEqual(stats.xmp_written, 1)
        self.assertEqual(list(plan.values()), ['red'])
        self.assertTrue(writer.has_existing_label(photos[4]))
        self.assertFalse(photos[5].path.with_suffix('.xmp').exists())

    def test_preserve_jpeg_embedded_label_protects_raw_pair(self):
        pipe, writer = self.pipeline()
        raw, jpg = self.photo('IMG_1.nef'), self.photo('IMG_1.jpg')
        writer.write(jpg, 'yellow')
        original = jpg.path.read_bytes()
        stats, plan = self.apply(pipe, writer, [raw, jpg], [(raw, 'red')])
        self.assertEqual(jpg.path.read_bytes(), original)
        self.assertFalse(raw.path.with_suffix('.xmp').exists())
        self.assertEqual(stats.labels_preserved_selected, 1)
        self.assertEqual(plan, {})

    def test_preserve_sidecar_protects_unlabelled_jpeg(self):
        pipe, writer = self.pipeline()
        jpg = self.photo('IMG_1.jpg')
        sidecar = self.side(jpg, 'Green')
        original = jpg.path.read_bytes(), sidecar.read_bytes()
        self.apply(pipe, writer, [jpg], [(jpg, 'reject')])
        self.assertEqual((jpg.path.read_bytes(), sidecar.read_bytes()), original)

    def test_preserve_empty_label_allows_write_without_losing_rating(self):
        pipe, writer = self.pipeline()
        photo = self.photo('IMG_1.nef')
        sidecar = self.side(photo, '')
        stats, _ = self.apply(pipe, writer, [photo], [(photo, 'reject')])
        self.assertIn('xmp:Label="Review"', sidecar.read_text())
        self.assertIn('xmp:Rating="5"', sidecar.read_text())
        self.assertEqual(stats.labels_preserved_selected, 0)

    def test_update_default_removes_only_active_action_labels(self):
        for choose, reject, expected in [(True, False, ('', '', 'Review', 'Green')),
                                         (False, True, ('Select', 'Second', '', 'Green')),
                                         (True, True, ('', '', '', 'Green'))]:
            with self.subTest(choose=choose, reject=reject):
                pipe, writer = self.pipeline('update', choose, reject)
                pipe.config['xmp'].pop('existing_label_policy')  # older configs
                photos = [self.photo(f'IMG_{i}.nef') for i in range(4)]
                sides = [self.side(photo, label) for photo, label in zip(photos, ['Select','Second','Review','Green'])]
                stats, _ = self.apply(pipe, writer, photos, [])
                for side, label in zip(sides, expected):
                    self.assertIn('xmp:Rating="5"', side.read_text())
                    if label:
                        self.assertIn(f'xmp:Label="{label}"', side.read_text())
                    else:
                        self.assertNotIn('xmp:Label=', side.read_text())
                self.assertEqual(stats.labels_preserved_selected, 0)

    def test_update_can_replace_other_label_on_new_selection(self):
        pipe, writer = self.pipeline('update')
        photo = self.photo('IMG_1.nef')
        sidecar = self.side(photo, 'Green')
        self.apply(pipe, writer, [photo], [(photo, 'red')])
        self.assertIn('xmp:Label="Select"', sidecar.read_text())
        self.assertIn('xmp:Rating="5"', sidecar.read_text())

    def test_bad_packet_blocks_all_preserve_writes(self):
        pipe, writer = self.pipeline()
        first, second = self.photo('IMG_1.nef'), self.photo('IMG_2.nef')
        second.path.with_suffix('.xmp').write_text('invalid XML')
        with self.assertRaises(AnalysisIncompleteError):
            self.apply(pipe, writer, [first, second], [(first, 'red'), (second, 'red')])
        self.assertFalse(first.path.with_suffix('.xmp').exists())

    def test_cancel_during_preflight_writes_nothing(self):
        pipe, writer = self.pipeline()
        photo = self.photo('IMG_1.nef')
        def cancel(_photo):
            pipe.cancel_event.set()
            return False
        with patch.object(writer, 'has_existing_label', side_effect=cancel):
            with self.assertRaises(CancelledError):
                self.apply(pipe, writer, [photo], [(photo, 'red')])
        self.assertFalse(photo.path.with_suffix('.xmp').exists())

    def test_failure_keeps_previous_labels(self):
        pipe, writer = self.pipeline('update')
        first, second = self.photo('IMG_1.nef'), self.photo('IMG_2.nef')
        sides = [self.side(first, 'Second'), self.side(second, 'Select')]
        original = [f.read_bytes() for f in sides]
        with patch.object(writer, "write", side_effect=PermissionError("locked")), self.assertLogs("photo_select_ai", "ERROR"):
            with self.assertRaises(AnalysisIncompleteError):
                self.apply(pipe, writer, [first, second], [(first, "red")])
        self.assertEqual([f.read_bytes() for f in sides], original)

    def test_successful_update_cleans_only_remaining_photos(self):
        pipe, writer = self.pipeline('update')
        first, second = self.photo('IMG_1.nef'), self.photo('IMG_2.nef')
        a, b = self.side(first, 'Second'), self.side(second, 'Select')
        self.apply(pipe, writer, [first, second], [(first, "red")])
        self.assertIn('xmp:Label="Select"', a.read_text())
        self.assertNotIn('xmp:Label=', b.read_text())
        self.assertIn('xmp:Rating="5"', b.read_text())

    def test_inactive_custom_name_does_not_block_bridge(self):
        pipe, _ = self.pipeline('update')
        pipe.config["xmp"].update(scheme="bridge", custom_red="Review")
        self.assertEqual(XmpWriter(pipe.config).reject, "Review")
        pipe.config["xmp"].update(scheme="custom", reject_label="Review")
        with self.assertRaises(ValueError):
            XmpWriter(pipe.config)

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            self.pipeline('invalid')
