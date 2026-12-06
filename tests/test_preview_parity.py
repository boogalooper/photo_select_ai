"""Pixel-level comparison with the 0.8.14 preview path."""
import unittest
from io import BytesIO
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from app.core.preview import load_preview, _resize_rgb


def reference(image, edge):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if max(rgb.size) > edge:
        rgb.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return np.asarray(rgb, dtype=np.uint8)


class PreviewParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rgb = Image.fromarray(np.random.default_rng(41).integers(
            0, 256, (217, 351, 3), dtype=np.uint8))

    def test_embedded_jpeg_orientations(self):
        for orientation in (None, 1, 2, 3, 4, 5, 6, 7, 8):
            buf = BytesIO()
            exif = Image.Exif()
            if orientation is not None:
                exif[274] = orientation
            self.rgb.save(buf, "JPEG", exif=exif)
            data = buf.getvalue()
            class Raw:
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def extract_thumb(self): return SimpleNamespace(format=1, data=data)
            module = SimpleNamespace(imread=lambda _: Raw(), ThumbFormat=SimpleNamespace(JPEG=1))
            with patch.dict("sys.modules", {"rawpy": module}):
                for edge in (63, 192, 351):
                    with self.subTest(orientation=orientation, edge=edge):
                        with Image.open(BytesIO(data)) as image:
                            image.load()
                            expected = reference(image, edge)
                        actual = load_preview(Path("test.nef"), edge)
                        np.testing.assert_array_equal(actual, expected)

    def test_modes(self):
        for mode in ("RGB", "RGBA", "L", "CMYK", "P", "I"):
            for edge in (71, 500):
                with self.subTest(mode=mode, edge=edge):
                    image = self.rgb.convert(mode)
                    expected = reference(image, edge)
                    actual = _resize_rgb(image, edge)
                    image.close()
                    np.testing.assert_array_equal(actual, expected)
