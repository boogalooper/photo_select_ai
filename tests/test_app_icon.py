"""Application icon assets and source/standalone integration."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
import tkinter as tk

from PIL import Image
from app.gui import app_icon


class AppIconTests(TestCase):
    def test_icon_contains_native_windows_sizes_and_alpha(self):
        expected = {(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)}
        with Image.open(app_icon.ASSETS / 'PhotoSelectAI.ico') as ico:
            self.assertEqual(ico.ico.sizes(), expected)
            for size in expected:
                image = ico.ico.getimage(size).convert('RGBA')
                self.assertEqual(image.size, size)
                self.assertLess(image.getpixel((0, 0))[3], 10)
                self.assertGreater(image.getpixel((size[0]//2, size[1]//2))[3], 245)
        with Image.open(app_icon.ASSETS / 'PhotoSelectAI.png') as png:
            self.assertEqual(png.mode, 'RGBA')
            self.assertEqual(png.size, (256, 256))

    def test_windows_uses_native_icon(self):
        window = Mock()
        with patch.object(app_icon.sys, 'platform', 'win32'), patch.object(app_icon.tk, 'PhotoImage') as photo:
            self.assertTrue(app_icon.set_window_icon(window))
        window.iconbitmap.assert_called_once_with(default=str(app_icon.ASSETS / 'PhotoSelectAI.ico'))
        photo.assert_not_called()

    def test_native_icon_failure_falls_back_to_png(self):
        window = Mock()
        window.iconbitmap.side_effect = tk.TclError('unavailable')
        with patch.object(app_icon.sys, 'platform', 'win32'), patch.object(app_icon.tk, 'PhotoImage') as photo:
            self.assertTrue(app_icon.set_window_icon(window))
            window.iconphoto.assert_called_once_with(True, photo.return_value)
            self.assertIs(window._app_icon_image, photo.return_value)

    def test_missing_assets_do_not_block_launch(self):
        window = Mock()
        window.iconbitmap.side_effect = tk.TclError('missing')
        with patch.object(app_icon.sys, 'platform', 'win32'), patch.object(app_icon.tk, 'PhotoImage', side_effect=tk.TclError('missing')), self.assertLogs('app.gui.app_icon', level='WARNING'):
            self.assertFalse(app_icon.set_window_icon(window))

    def test_build_uses_same_icon_for_both_executables_and_shortcut(self):
        root = app_icon.ASSETS.parents[1]
        build = (root / 'build_windows.ps1').read_text(encoding='utf-8')
        iss = (root / 'PhotoSelectAI.iss').read_text(encoding='utf-8')
        self.assertIn('--windows-icon-from-ico=app/assets/PhotoSelectAI.ico', build)
        for suffix in ('ico', 'png'):
            asset = f'app/assets/PhotoSelectAI.{suffix}'
            self.assertIn(f'--include-data-files={asset}={asset}', build)
        self.assertIn(r'SetupIconFile=app\assets\PhotoSelectAI.ico', iss)
        self.assertIn(r'IconFilename: "{app}\PhotoSelectAI.exe"', iss)
        self.assertIn(r'UninstallDisplayIcon={app}\PhotoSelectAI.exe', iss)
