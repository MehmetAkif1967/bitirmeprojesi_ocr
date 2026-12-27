from pathlib import Path
from typing import List
import cv2
import numpy as np
from PIL import Image
import pymupdf

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
SUPPORTED_PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = SUPPORTED_IMAGE_EXTS | SUPPORTED_PDF_EXTS


def load_document_pages(file_path: str, max_long_side: int = 1600, dpi: int = 200) -> List[np.ndarray]:
    """
    Loads an image or multi-page PDF and returns a list of RGB numpy arrays.
    Uses Pillow instead of cv2.imread to support TIFF files and Unicode paths on Windows.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    ext = path.suffix.lower()
    pages_rgb: List[np.ndarray] = []

    if ext in SUPPORTED_IMAGE_EXTS:
        with Image.open(path) as pil_img:
            pages_rgb.append(np.array(pil_img.convert("RGB")))
    elif ext in SUPPORTED_PDF_EXTS:
        with pymupdf.open(path) as pdf:
            for page in pdf:
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                pages_rgb.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy())
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTS)}")

    processed_pages: List[np.ndarray] = []
    for img in pages_rgb:
        h, w = img.shape[:2]
        long_side = max(h, w)
        if long_side > max_long_side:
            scale = max_long_side / float(long_side)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        processed_pages.append(img)

    return processed_pages