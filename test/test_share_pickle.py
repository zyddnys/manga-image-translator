import io
import pickle
import unittest

from PIL import Image

from manga_translator.mode.share import restricted_loads


class SharePickleTests(unittest.TestCase):
    def test_image_with_rational_dpi(self):
        stream = io.BytesIO()
        Image.new("RGB", (8, 8)).save(stream, "TIFF", dpi=(300, 300))
        with Image.open(stream) as image:
            restored = restricted_loads(pickle.dumps({"image": image}))["image"]
            self.assertEqual(restored.info["dpi"], (300, 300))
            self.assertEqual(restored.tobytes(), image.tobytes())

    def test_unrelated_type_remains_blocked(self):
        from decimal import Decimal

        with self.assertRaises(pickle.UnpicklingError):
            restricted_loads(pickle.dumps(Decimal("1.5")))
