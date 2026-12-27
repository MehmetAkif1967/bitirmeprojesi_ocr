from pathlib import Path
from typing import List
import cv2
import numpy as np
from PIL import Image
from pdf2image import convert_from_path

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
        pil_pages = convert_from_path(str(path), dpi=dpi)
        for pil_img in pil_pages:
            pages_rgb.append(np.array(pil_img.convert("RGB")))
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