"""Lightweight, CPU-only visual evidence for ProdGuard.

No classifier is trained on authentic/counterfeit images. Comparisons are
descriptive; they do not alter the original review/metadata risk model.
"""
from io import BytesIO
import hashlib
import re
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_SIDE = 1400
FORMATS = {"JPEG", "PNG", "WEBP"}


def load_photo(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a nonempty photo of at most 10 MB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in FORMATS:
                raise ValueError("Only JPEG, PNG and WebP photos are supported.")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Photo must contain at most 20 megapixels.")
            image = ImageOps.exif_transpose(source)
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                image = background.convert("RGB")
            else:
                image = image.convert("RGB")
            if min(image.size) < 32:
                raise ValueError("Photo must be at least 32 pixels on each side.")
            return image.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not decode a valid, supported photo.") from exc


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def difference_hash(image):
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return (gray[:, 1:] > gray[:, :-1]).ravel()


def color_histogram(image):
    rgb = np.asarray(image.resize((128, 128), Image.Resampling.BILINEAR))
    # Quantize RGB jointly into 8 x 8 x 8 bins.
    q = rgb.astype(np.int32) // 32
    bins = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]
    counts = np.bincount(bins.ravel(), minlength=512).astype(float)
    return counts / counts.sum()


def compare_photos(photo, reference):
    distance = int(np.count_nonzero(difference_hash(photo) != difference_hash(reference)))
    overlap = float(np.minimum(color_histogram(photo), color_histogram(reference)).sum())
    result = {
        "pixel_identical": photo.size == reference.size and np.array_equal(np.asarray(photo), np.asarray(reference)),
        "hash_distance": distance,
        "color_overlap": float(np.clip(overlap, 0, 1)),
        "feature_status": "unavailable",
        "feature_matches": None,
        "feature_inliers": None,
    }
    try:
        import cv2
        gray_a = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(np.asarray(reference), cv2.COLOR_RGB2GRAY)
        orb = cv2.ORB_create(nfeatures=800)
        k1, d1 = orb.detectAndCompute(gray_a, None)
        k2, d2 = orb.detectAndCompute(gray_b, None)
        if d1 is None or d2 is None or min(len(d1), len(d2)) < 2:
            result["feature_status"] = "insufficient visible features"
            return result
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        result["feature_matches"] = len(good)
        result["feature_status"] = "computed"
        if len(good) >= 4:
            pts1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
            if mask is not None:
                result["feature_inliers"] = int(mask.sum())
    except ImportError:
        pass
    except Exception:
        result["feature_status"] = "feature matching could not complete"
    return result


def read_packaging_text(photo):
    executable = shutil.which("tesseract")
    if not executable:
        return {"status": "unavailable (Tesseract not installed)", "text": ""}
    try:
        image = ImageOps.autocontrast(photo.convert("L"))
        proc = subprocess.run(
            [executable, "stdin", "stdout", "-l", "eng", "--psm", "11"],
            input=png_bytes(image), capture_output=True, timeout=18, check=True,
        )
        text = proc.stdout.decode("utf-8", errors="replace").strip()[:4000]
        return {"status": "read" if text else "no readable text", "text": text}
    except (OSError, subprocess.SubprocessError):
        return {"status": "OCR could not complete", "text": ""}


def label_match(expected, observed):
    expected_tokens = re.findall(r"[^\W_]+", expected.casefold(), flags=re.UNICODE)
    actual_tokens = re.findall(r"[^\W_]+", observed.casefold(), flags=re.UNICODE)
    if not expected_tokens or not actual_tokens:
        return "Not assessed"
    n = len(expected_tokens)
    return ("Found in OCR text" if any(actual_tokens[i:i+n] == expected_tokens
                                      for i in range(len(actual_tokens) - n + 1))
            else "Not found in OCR text")


def read_qr(photo):
    try:
        import cv2
    except ImportError:
        return {"status": "unavailable (OpenCV not installed)", "payload": ""}
    try:
        gray = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2GRAY)
        data, points, _ = cv2.QRCodeDetector().detectAndDecode(gray)
        if data:
            return {"status": "decoded", "payload": data[:2000]}
        return {"status": "QR detected but unreadable" if points is not None else "no QR detected", "payload": ""}
    except Exception:
        return {"status": "QR scan could not complete", "payload": ""}


def assess_photo(photo, reference=None, brand="", model=""):
    ocr = read_packaging_text(photo)
    return {
        "dimensions": list(photo.size),
        "ocr": ocr,
        "brand_match": label_match(brand, ocr["text"]),
        "model_match": label_match(model, ocr["text"]),
        "qr": read_qr(photo),
        "comparison": compare_photos(photo, reference) if reference is not None else None,
    }


def sample_photos(different=False):
    """Synthetic boxes created for an interactive, reproducible demo."""
    def box(brand, model, color, variant=False):
        im = Image.new("RGB", (960, 640), "#f1f5f9")
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((90, 60, 870, 580), radius=28, fill=color, outline="#172b40", width=9)
        d.rectangle((130, 105, 830, 370), fill="white")
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 58)
            small = ImageFont.truetype("DejaVuSans.ttf", 40)
        except OSError:
            font = ImageFont.load_default(size=58)
            small = ImageFont.load_default(size=40)
        d.text((160, 130), brand, fill="#15263e", font=font)
        d.text((160, 225), model, fill="#15263e", font=small)
        d.text((160, 300), "DEMO PACKAGING", fill="#15263e", font=small)
        d.ellipse((155, 408, 265, 518), outline="white", width=12)
        d.line((210, 418, 210, 507), fill="white", width=10)
        d.line((165, 465, 255, 465), fill="white", width=10)
        try:
            import qrcode
            qr = qrcode.make("PRODGUARD-DEMO:" + model).convert("RGB").resize((158, 158), Image.Resampling.NEAREST)
            im.paste(qr, (665, 394))
        except ImportError:
            pass
        return im
    reference = box("EXAMPLEBRAND", "X1", "#1d4ed8")
    photo = box("OTHERBRAND", "Z9", "#a31c24") if different else reference.copy()
    return png_bytes(photo), png_bytes(reference)
