import importlib.util
import shutil
import unittest
from PIL import Image
from visual_analysis import (load_photo, png_bytes, compare_photos, label_match,
                             sample_photos, read_packaging_text, assess_photo, read_qr)


class VisualEvidenceTests(unittest.TestCase):
    def test_invalid_photo(self):
        with self.assertRaises(ValueError):
            load_photo(b"not a photo")
        with self.assertRaises(ValueError):
            load_photo(png_bytes(Image.new("RGB", (8, 8))))

    def test_identical_sample(self):
        a, b = sample_photos(False)
        result = compare_photos(load_photo(a), load_photo(b))
        self.assertTrue(result["pixel_identical"])
        self.assertEqual(result["hash_distance"], 0)
        self.assertAlmostEqual(result["color_overlap"], 1)

    def test_different_sample(self):
        a, b = sample_photos(True)
        result = compare_photos(load_photo(a), load_photo(b))
        self.assertFalse(result["pixel_identical"])
        self.assertGreater(result["hash_distance"], 0)
        self.assertLess(result["color_overlap"], 1)

    def test_label_token_boundaries(self):
        self.assertEqual(label_match("X1", "Brand X10"), "Not found in OCR text")
        self.assertEqual(label_match("ExampleBrand", "EXAMPLEBRAND X1"), "Found in OCR text")
        self.assertEqual(label_match("", "Brand"), "Not assessed")
        self.assertEqual(label_match("Brand", ""), "Not assessed")

    def test_missing_reference(self):
        a, _ = sample_photos()
        self.assertIsNone(assess_photo(load_photo(a))["comparison"])

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract not installed")
    def test_ocr_different_packaging(self):
        a, b = sample_photos(True)
        self.assertIn("OTHERBRAND", read_packaging_text(load_photo(a))["text"].upper())
        self.assertIn("EXAMPLEBRAND", read_packaging_text(load_photo(b))["text"].upper())

    @unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("qrcode"), "QR dependencies not installed")
    def test_qr_decode(self):
        a, _ = sample_photos()
        self.assertEqual(read_qr(load_photo(a))["payload"], "PRODGUARD-DEMO:X1")


if __name__ == "__main__":
    unittest.main()
