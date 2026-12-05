import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from app.core.config import load_config, merged_config
from app.core.models import PhotoFile
from app.xmp.writer import XmpWriter


class LabelSchemeTests(unittest.TestCase):
    def test_schemes_select_all_three_labels(self):
        for scheme, expected in (
            ('bridge', ('Select', 'Second', 'Review')),
            ('lightroom', ('Red', 'Yellow', 'Blue')),
            ('custom', ('My Red', 'My Yellow', 'My Reject')),
        ):
            with self.subTest(scheme=scheme):
                config = merged_config(load_config(), {'xmp': {
                    'scheme': scheme, 'custom_red': 'My Red',
                    'custom_yellow': 'My Yellow', 'reject_label': 'My Reject'},
                    'runtime': {'mark_rejects': True}})
                writer = XmpWriter(config)
                self.assertEqual((writer.red, writer.yellow, writer.reject), expected)
                with TemporaryDirectory() as directory:
                    path = Path(directory) / 'IMG_0001.nef'
                    path.touch()
                    photo = PhotoFile(path, datetime(2026, 1, 1), 1, '.nef')
                    sidecar = writer.write(photo, 'reject')
                    self.assertIn(expected[2], sidecar.read_text(encoding='utf-8'))
                    self.assertFalse(writer.has_other_label(photo))
                    self.assertTrue(writer.clear_label(photo, 'reject'))
                    self.assertNotIn(expected[2], sidecar.read_text(encoding='utf-8'))

    def test_custom_label_is_validated_only_when_active(self):
        config = merged_config(load_config(), {'xmp': {'reject_label': ''},
                                               'runtime': {'mark_rejects': True}})
        self.assertEqual(XmpWriter(config).reject, 'Review')
        config['xmp']['scheme'] = 'lightroom'
        self.assertEqual(XmpWriter(config).reject, 'Blue')
        config['xmp']['scheme'] = 'custom'
        with self.assertRaises(ValueError):
            XmpWriter(config)
