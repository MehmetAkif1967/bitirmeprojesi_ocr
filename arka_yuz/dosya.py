"""Dosya yönetimi: yüklenen dosyanın doğrulanması ve sayfa görüntülerinin üretilmesi (SDD 6.4)."""
import io
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageOps

from . import ayarlar

UZANTI = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".pdf": "PDF"}


class DosyaHatasi(Exception):
    def __init__(self, kod, mesaj):
        super().__init__(mesaj)
        self.kod, self.mesaj = kod, mesaj


def dogrula(ad: str, veri: bytes) -> tuple[str, int]:
    """Uzantıyı ve gerçek içeriği denetler; (uzantı, sayfa sayısı) döndürür."""
    uzanti = Path(ad or "").suffix.lower()
    if uzanti not in UZANTI:
        raise DosyaHatasi("unsupported_format", "Yalnızca JPG, JPEG, PNG ve PDF dosyaları desteklenir.")
    if not veri:
        raise DosyaHatasi("empty_file", "Dosya boş.")
    if len(veri) > ayarlar.MAX_DOSYA:
        raise DosyaHatasi("file_too_large", f"Dosya en fazla {ayarlar.MAX_DOSYA // 1024 // 1024} MB olabilir.")
    bozuk = DosyaHatasi("corrupt_file", "Dosya bozuk veya içeriği uzantısıyla uyuşmuyor.")
    if uzanti == ".pdf":
        if b"%PDF-" not in veri[:1024]:
            raise bozuk
        try:
            with pymupdf.open(stream=veri, filetype="pdf") as d:
                kilitli, sayfa = d.needs_pass, 0 if d.needs_pass else d.page_count
        except Exception as e:
            raise bozuk from e
        if kilitli:
            raise DosyaHatasi("encrypted_pdf", "Parola korumalı PDF dosyaları işlenemez.")
        if sayfa < 1:
            raise bozuk
        if sayfa > ayarlar.MAX_SAYFA:
            raise DosyaHatasi("too_many_pages", f"PDF en fazla {ayarlar.MAX_SAYFA} sayfa olabilir.")
        return uzanti, sayfa
    try:
        with Image.open(io.BytesIO(veri), formats=("JPEG", "PNG")) as g:
            if g.format != UZANTI[uzanti]:
                raise bozuk
            if g.width * g.height > ayarlar.MAX_PIKSEL:
                raise DosyaHatasi("image_too_large", "Görüntünün çözünürlüğü çok yüksek.")
            g.load()
    except DosyaHatasi:
        raise
    except Exception as e:
        raise bozuk from e
    return uzanti, 1


def sayfa_goruntusu(yol: Path, sayfa_no: int) -> tuple[Image.Image, int | None]:
    """Sayfayı RGB görüntü olarak üretir; (görüntü, dpi) döndürür. Tespit ve arayüz aynı işlevi kullanır,
    bu sayede kayıtlı koordinatlar gösterilen görüntüyle eşleşir."""
    if yol.suffix == ".pdf":
        with pymupdf.open(yol) as d:
            s = d[sayfa_no - 1]
            piksel = s.rect.width * s.rect.height * (ayarlar.PDF_DPI / 72) ** 2
            dpi = ayarlar.PDF_DPI if piksel <= ayarlar.MAX_PIKSEL else int(ayarlar.PDF_DPI * (ayarlar.MAX_PIKSEL / piksel) ** 0.5)
            p = s.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            return Image.frombytes("RGB", (p.width, p.height), p.samples), dpi
    if sayfa_no != 1:
        raise IndexError(sayfa_no)
    with Image.open(yol) as g:
        g = ImageOps.exif_transpose(g)
        if g.mode in ("RGBA", "LA", "P"):
            g = g.convert("RGBA")
            zemin = Image.new("RGBA", g.size, "white")
            g = Image.alpha_composite(zemin, g)
        return g.convert("RGB"), None


def bgr(g: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(g)[..., ::-1])
