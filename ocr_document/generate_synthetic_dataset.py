import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config


# ---------------------------------------------------------------------------
# Turkish domain vocabulary pools (document content only)
# ---------------------------------------------------------------------------
FIRST_NAMES = [
    "Ahmet", "Mehmet", "Mustafa", "Ali", "Hüseyin", "Hasan", "İbrahim", "İsmail",
    "Ömer", "Yusuf", "Murat", "Emre", "Burak", "Fatma", "Ayşe", "Emine",
    "Hatice", "Zeynep", "Elif", "Merve", "Selin", "Deniz", "Kerem", "Caner",
]
LAST_NAMES = [
    "Yılmaz", "Kaya", "Demir", "Çelik", "Şahin", "Yıldız", "Yıldırım", "Öztürk",
    "Aydın", "Özdemir", "Arslan", "Doğan", "Kılıç", "Aslan", "Çetin", "Kara",
    "Koç", "Kurt", "Özkan", "Şimşek", "Polat", "Korkmaz", "Güneş", "Acar",
]
COMPANIES = [
    "Anadolu Teknik Mühendislik A.Ş.",
    "Başkent Bilişim ve Yazılım Ltd. Şti.",
    "Marmara Lojistik Dağıtım Tic. A.Ş.",
    "Ege Gıda Sanayi ve Ticaret Ltd. Şti.",
    "Kuzey Elektrik Otomasyon A.Ş.",
    "Çankaya Kırtasiye ve Büro Malzemeleri Ltd. Şti.",
    "Toros Yapı Malzemeleri San. Tic. A.Ş.",
    "Boğaziçi Danışmanlık Hizmetleri A.Ş.",
    "Karadeniz Makina İmalat Ltd. Şti.",
    "Ostim Medikal Sistemler San. A.Ş.",
    "Yıldız Tekstil Konfeksiyon Ltd. Şti.",
    "Gazi Enerji ve Güneş Sistemleri A.Ş.",
]
BANKS = [
    "T.C. ZİRAAT BANKASI A.Ş.",
    "TÜRKİYE İŞ BANKASI A.Ş.",
    "TÜRKİYE VAKIFLAR BANKASI T.A.O.",
    "TÜRKİYE HALK BANKASI A.Ş.",
    "YAPI VE KREDİ BANKASI A.Ş.",
    "AKBANK T.A.Ş.",
    "TÜRKİYE GARANTİ BANKASI A.Ş.",
    "QNB FİNANSBANK A.Ş.",
]
CITIES = [
    "ANKARA", "İSTANBUL", "İZMİR", "BURSA", "ANTALYA",
    "KONYA", "KAYSERİ", "ESKİŞEHİR", "ADANA", "TRABZON",
]
DISTRICTS = [
    "Çankaya", "Keçiören", "Yenimahalle", "Kadıköy", "Beşiktaş",
    "Bornova", "Nilüfer", "Selçuklu", "Melikgazi", "Tepebaşı",
]
TAX_OFFICES = [
    "Çankaya V.D.", "Kızılbey V.D.", "Ulus V.D.", "Mecidiyeköy V.D.",
    "Kozyatağı V.D.", "Bornova V.D.", "Gökdere V.D.", "Erciyes V.D.",
]
ITEMS = [
    ("Yazılım Lisans Bedeli", "Adet"),
    ("Sunucu Bakım ve Destek Hizmeti", "Ay"),
    ("Endüstriyel Sensör Modülü", "Adet"),
    ("A4 Fotokopi Kağıdı (500'lü)", "Paket"),
    ("Kurumsal Ağ Anahtarı 24 Port", "Adet"),
    ("Teknik Danışmanlık Hizmeti", "Saat"),
    ("Lojistik Nakliye Bedeli", "Sefer"),
    ("Güç Kaynağı Ünitesi 750W", "Adet"),
    ("Büro Malzemesi Paketi", "Koli"),
    ("Toner Kartuş Siyah", "Adet"),
]
RETAIL_ITEMS = [
    "SÜT 1L TAM YAĞLI", "EKMEK TAM BUĞDAY", "BEYAZ PEYNİR 500G",
    "ÇAY RİZE 1000G", "KAHVE TÜRK 100G", "MADEN SUYU 6'LI",
    "MAKARNA 500G", "ZEYTİNYAĞI 1L", "YUMURTA 15'Lİ", "DETERJAN 3KG",
    "POŞET", "SU 1.5L", "YOĞURT 1KG", "DOMATES KG",
]
TRANSFER_DESCRIPTIONS = [
    "Kira ödemesi", "Fatura tahsilatı", "Hizmet bedeli transferi",
    "Sipariş ön ödemesi", "Aidat ödemesi", "Cari hesap mahsubu",
    "Mal alım bedeli", "Danışmanlık ücreti", "Eğitim harcı ödemesi",
]

OCR_CONFUSIONS = {
    "Ş": "§", "İ": "I", "ı": "i", "ğ": "g", "Ğ": "G",
    "ü": "u", "ö": "o", "ç": "c", "0": "O", "1": "l",
}


# ---------------------------------------------------------------------------
# Font management & text helpers
# ---------------------------------------------------------------------------
class FontManager:
    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.regular_paths, self.bold_paths, self.mono_paths = self._discover_fonts()
        if not self.regular_paths:
            raise RuntimeError(
                "No Turkish-capable TrueType fonts found in Windows/Linux font directories."
            )

    @staticmethod
    def _discover_fonts() -> Tuple[List[str], List[str], List[str]]:
        win_dir = Path("C:/Windows/Fonts")
        linux_dir = Path("/usr/share/fonts/truetype/dejavu")

        reg_candidates = [
            win_dir / "arial.ttf",
            win_dir / "calibri.ttf",
            win_dir / "tahoma.ttf",
            win_dir / "verdana.ttf",
            win_dir / "times.ttf",
            win_dir / "segoeui.ttf",
            linux_dir / "DejaVuSans.ttf",
            linux_dir / "DejaVuSerif.ttf",
        ]
        bold_candidates = [
            win_dir / "arialbd.ttf",
            win_dir / "calibrib.ttf",
            win_dir / "tahomabd.ttf",
            win_dir / "verdanab.ttf",
            win_dir / "timesbd.ttf",
            win_dir / "segoeuib.ttf",
            linux_dir / "DejaVuSans-Bold.ttf",
            linux_dir / "DejaVuSerif-Bold.ttf",
        ]
        mono_candidates = [
            win_dir / "cour.ttf",
            win_dir / "consola.ttf",
            linux_dir / "DejaVuSansMono.ttf",
        ]

        regs = [str(p) for p in reg_candidates if p.exists()]
        bolds = [str(p) for p in bold_candidates if p.exists()] or regs
        monos = [str(p) for p in mono_candidates if p.exists()] or regs
        return regs, bolds, monos

    def get(self, family: str, size: int, rng: random.Random) -> ImageFont.FreeTypeFont:
        pool = self.regular_paths
        if family == "bold":
            pool = self.bold_paths
        elif family == "mono":
            pool = self.mono_paths
        path = rng.choice(pool)
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size=size)
        return self._cache[key]

    def pick_pair(self, rng: random.Random) -> Tuple[str, str]:
        idx = rng.randrange(len(self.regular_paths))
        reg = self.regular_paths[idx]
        bold = self.bold_paths[idx % len(self.bold_paths)]
        return reg, bold

    def load(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size=size)
        return self._cache[key]


def number_to_turkish_words(n: int) -> str:
    """Converts a positive integer (0..999,999) into uppercase Turkish words."""
    ones = ["", "BİR", "İKİ", "ÜÇ", "DÖRT", "BEŞ", "ALTI", "YEDİ", "SEKİZ", "DOKUZ"]
    tens = ["", "ON", "YİRMİ", "OTUZ", "KIRK", "ELLİ", "ALTMIŞ", "YETMİŞ", "SEKSEN", "DOKSAN"]

    def under_thousand(num: int) -> str:
        parts: List[str] = []
        h = num // 100
        rem = num % 100
        if h == 1:
            parts.append("YÜZ")
        elif h > 1:
            parts.append(f"{ones[h]} YÜZ")
        t = rem // 10
        o = rem % 10
        if t > 0:
            parts.append(tens[t])
        if o > 0:
            parts.append(ones[o])
        return " ".join(parts)

    if n == 0:
        return "SIFIR"

    parts: List[str] = []
    thousands = n // 1000
    rest = n % 1000
    if thousands == 1:
        parts.append("BİN")
    elif thousands > 1:
        parts.append(f"{under_thousand(thousands)} BİN")
    if rest > 0:
        parts.append(under_thousand(rest))
    return " ".join(parts)


def format_tr_currency(value: float) -> str:
    s = f"{value:,.2f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def random_date(rng: random.Random, year_start: int = 2022, year_end: int = 2026) -> str:
    d = rng.randint(1, 28)
    m = rng.randint(1, 12)
    y = rng.randint(year_start, year_end)
    sep = rng.choice([".", "/", "-"])
    return f"{d:02d}{sep}{m:02d}{sep}{y}"


def random_iban(rng: random.Random) -> str:
    digits = "".join(str(rng.randint(0, 9)) for _ in range(24))
    return f"TR{digits[:2]} {digits[2:6]} {digits[6:10]} {digits[10:14]} {digits[14:18]} {digits[18:22]} {digits[22:24]}"


def random_person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def random_address(rng: random.Random) -> str:
    streets = ["Atatürk Bulvarı", "İstiklal Cad.", "Cumhuriyet Mah.", "Gazi Cad.", "Barbaros Sok.", "Tunalı Hilmi Cad."]
    return f"{rng.choice(streets)} No:{rng.randint(1, 180)}/{rng.randint(1, 24)} {rng.choice(DISTRICTS)}/{rng.choice(CITIES)}"


def inject_ocr_noise(text: str, noise_rate: float, rng: random.Random) -> str:
    if noise_rate <= 0.0:
        return text
    out: List[str] = []
    for ch in text:
        r = rng.random()
        if ch in OCR_CONFUSIONS and r < noise_rate:
            out.append(OCR_CONFUSIONS[ch])
        elif ch == " " and r < noise_rate * 0.5:
            continue
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------
def record_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    lines_out: List[str],
) -> None:
    draw.text(xy, text, font=font, fill=fill)
    if text.strip():
        lines_out.append(text.strip())


def draw_qr_box(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], rng: random.Random) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle(box, fill=(255, 255, 255), outline=(30, 30, 30), width=1)
    cell = max(4, (x2 - x1) // 15)
    for gx in range(x1 + 4, x2 - cell, cell):
        for gy in range(y1 + 4, y2 - cell, cell):
            if rng.random() < 0.48:
                draw.rectangle((gx, gy, gx + cell - 1, gy + cell - 1), fill=(20, 20, 20))


def draw_barcode(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], rng: random.Random) -> None:
    x1, y1, x2, y2 = box
    x = x1
    while x < x2 - 2:
        w = rng.choice([1, 2, 3])
        if rng.random() < 0.55:
            draw.rectangle((x, y1, min(x + w, x2), y2), fill=(25, 25, 25))
        x += w + rng.choice([1, 2])


def make_paper_canvas(width: int, height: int, rng: random.Random, tint: str = "white") -> Image.Image:
    if tint == "cheque":
        base = rng.choice([(240, 246, 252), (244, 250, 242), (252, 248, 238), (246, 244, 252)])
    elif tint == "note":
        base = rng.choice([(252, 249, 236), (245, 248, 245), (250, 246, 240), (244, 246, 250)])
    else:
        v = rng.randint(244, 255)
        base = (v, v, rng.randint(max(240, v - 4), 255))
    return Image.new("RGB", (width, height), color=base)


def apply_scan_degradation(img_pil: Image.Image, rng: random.Random) -> Image.Image:
    """Applies mild realistic scan/photo artifacts: rotation, noise, blur, illumination."""
    arr = np.array(img_pil, dtype=np.uint8)
    h, w = arr.shape[:2]

    # Mild rotation
    angle = rng.uniform(-2.5, 2.5)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border_val = tuple(int(c) for c in arr[0, 0])
    arr = cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=border_val)

    # Optional faint illumination gradient (scan shadow)
    if rng.random() < 0.35:
        grad = np.linspace(rng.uniform(0.90, 0.98), rng.uniform(1.0, 1.05), w, dtype=np.float32)
        if rng.random() < 0.5:
            grad = grad[::-1]
        arr = np.clip(arr.astype(np.float32) * grad[None, :, None], 0, 255).astype(np.uint8)

    # Optional light Gaussian blur
    if rng.random() < 0.30:
        arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=rng.uniform(0.3, 0.8))

    # Brightness and contrast jitter
    alpha = rng.uniform(0.92, 1.08)
    beta = rng.uniform(-10.0, 10.0)
    arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # Mild sensor/scanner noise
    sigma = rng.uniform(1.5, 6.5)
    noise = np.random.normal(0, sigma, arr.shape).astype(np.float32)
    arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)


def embed_on_a4_scan(card_img: Image.Image, rng: random.Random) -> Image.Image:
    """Places a landscape form (cheque/note) onto an A4 scanned page to break aspect-ratio shortcuts."""
    a4 = make_paper_canvas(820, 1120, rng, tint="white")
    cw, ch = card_img.size
    target_w = rng.randint(680, 760)
    target_h = int(ch * (target_w / float(cw)))
    resized = card_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    x_off = (820 - target_w) // 2 + rng.randint(-15, 15)
    y_off = rng.choice([rng.randint(40, 140), rng.randint(250, 420)])
    a4.paste(resized, (max(10, x_off), max(10, y_off)))
    return a4


# ---------------------------------------------------------------------------
# Class 0: Cheque (5 distinct templates)
# ---------------------------------------------------------------------------
def generate_cheque(template_id: int, fm: FontManager, rng: random.Random) -> Tuple[Image.Image, str]:
    reg_p, bold_p = fm.pick_pair(rng)
    f_lg = fm.load(bold_p, 22)
    f_md = fm.load(bold_p, 16)
    f_sm = fm.load(reg_p, 14)
    f_xs = fm.load(reg_p, 12)
    f_mono = fm.get("mono", 16, rng)

    bank = rng.choice(BANKS)
    branch = f"{rng.choice(DISTRICTS).upper()} ŞUBESİ"
    city = rng.choice(CITIES)
    date_str = random_date(rng)
    amount_int = rng.choice([2500, 7500, 12400, 25000, 48750, 85000, 120000, 245500])
    amount_str = f"#{format_tr_currency(float(amount_int))} TL#"
    words = f"YALNIZ {number_to_turkish_words(amount_int)} TÜRK LİRASI"
    payee = rng.choice(["HAMİLİNE", rng.choice(COMPANIES), random_person(rng).upper()])
    drawer = rng.choice(COMPANIES)
    cheque_no = str(rng.randint(1000000, 9999999))
    iban = random_iban(rng)
    vkn = str(rng.randint(1000000000, 9999999999))
    micr = f"C{cheque_no}C  {rng.randint(1000,9999)}:{rng.randint(10000000,99999999)}A  {rng.randint(10,99)}"

    w, h = 920, 430
    img = make_paper_canvas(w, h, rng, tint="cheque")
    draw = ImageDraw.Draw(img)
    lines: List[str] = []
    ink = (25, 30, 45)
    accent = rng.choice([(20, 65, 130), (15, 95, 70), (120, 35, 45), (50, 50, 90)])

    if template_id == 0:
        # Classic double-bordered landscape cheque
        draw.rectangle((14, 14, w - 14, h - 14), outline=accent, width=3)
        draw.rectangle((22, 22, w - 22, h - 22), outline=accent, width=1)
        record_text(draw, (38, 34), bank, f_lg, accent, lines)
        record_text(draw, (38, 62), branch, f_sm, ink, lines)
        record_text(draw, (650, 36), f"ÇEK NO: {cheque_no}", f_md, ink, lines)
        record_text(draw, (650, 62), f"KEŞİDE TARİHİ: {date_str}", f_sm, ink, lines)
        draw.rectangle((645, 95, 885, 138), fill=(255, 255, 255), outline=accent, width=2)
        record_text(draw, (655, 108), amount_str, f_md, ink, lines)
        record_text(draw, (38, 115), f"KEŞİDE YERİ: {city}", f_sm, ink, lines)
        record_text(draw, (38, 160), f"KARŞILIĞI BU ÇEK İLE: {payee} EMRİNE", f_sm, ink, lines)
        draw.line((38, 184, 880, 184), fill=(150, 150, 150), width=1)
        record_text(draw, (38, 200), f"ÖDEYİNİZ (YAZI İLE): {words}", f_sm, ink, lines)
        draw.line((38, 224, 880, 224), fill=(150, 150, 150), width=1)
        record_text(draw, (38, 252), f"HESAP SAHİBİ: {drawer}", f_xs, ink, lines)
        record_text(draw, (38, 274), f"IBAN: {iban}  |  VKN: {vkn}", f_xs, ink, lines)
        draw.rectangle((660, 255, 875, 330), outline=(130, 130, 130), width=1)
        record_text(draw, (720, 265), "KAŞE VE İMZA", f_xs, (90, 90, 90), lines)
        record_text(draw, (110, 372), micr, f_mono, ink, lines)

    elif template_id == 1:
        # Left vertical color band + QR code
        draw.rectangle((0, 0, 58, h), fill=accent)
        draw.rectangle((58, 12, w - 12, h - 12), outline=(140, 140, 140), width=1)
        record_text(draw, (78, 26), bank, f_lg, accent, lines)
        record_text(draw, (78, 54), f"{branch} - {city}", f_sm, ink, lines)
        draw_qr_box(draw, (790, 24, 892, 126), rng)
        record_text(draw, (520, 32), f"Çek Yaprağı No: {cheque_no}", f_sm, ink, lines)
        record_text(draw, (520, 56), f"Düzenleme Tarihi: {date_str}", f_sm, ink, lines)
        record_text(draw, (520, 86), f"TUTAR: {amount_str}", f_md, accent, lines)
        record_text(draw, (78, 145), f"LEHDAR / HAMİLİNE: {payee}", f_sm, ink, lines)
        record_text(draw, (78, 185), f"YALNIZ: {words}", f_sm, ink, lines)
        record_text(draw, (78, 232), f"KEŞİDECİ: {drawer}", f_sm, ink, lines)
        record_text(draw, (78, 256), f"IBAN: {iban}", f_xs, ink, lines)
        record_text(draw, (690, 270), "İMZA ALANI", f_xs, (80, 80, 80), lines)
        draw.line((650, 325, 880, 325), fill=ink, width=1)
        record_text(draw, (95, 375), micr, f_mono, ink, lines)
        img = embed_on_a4_scan(img, rng)

    elif template_id == 2:
        # Minimalist boxed header + right-aligned amount
        draw.rectangle((16, 16, w - 16, 86), fill=accent)
        record_text(draw, (32, 30), bank, f_lg, (255, 255, 255), lines)
        record_text(draw, (32, 58), branch, f_xs, (235, 235, 235), lines)
        record_text(draw, (650, 36), f"NO: {cheque_no}", f_md, (255, 255, 255), lines)
        record_text(draw, (32, 108), f"Keşide Yeri / Tarihi: {city} / {date_str}", f_sm, ink, lines)
        draw.rectangle((610, 102, 888, 142), outline=ink, width=2)
        record_text(draw, (624, 112), amount_str, f_md, ink, lines)
        record_text(draw, (32, 162), f"Bu çek karşılığında {payee} emrine ödeyiniz.", f_sm, ink, lines)
        record_text(draw, (32, 198), f"Yazı ile Tutar: {words}", f_sm, ink, lines)
        record_text(draw, (32, 248), f"Keşideci Unvan: {drawer}", f_xs, ink, lines)
        record_text(draw, (32, 270), f"VKN: {vkn}  |  Hesap IBAN: {iban}", f_xs, ink, lines)
        draw.line((640, 320, 875, 320), fill=ink, width=1)
        record_text(draw, (715, 326), "Yetkili İmza", f_xs, ink, lines)
        record_text(draw, (120, 376), micr, f_mono, ink, lines)

    elif template_id == 3:
        # Validation template: tabular cheque layout on A4
        draw.rectangle((20, 20, w - 20, h - 20), outline=ink, width=2)
        record_text(draw, (35, 32), f"{bank}  |  {branch}", f_md, accent, lines)
        draw.line((20, 66, w - 20, 66), fill=ink, width=1)
        record_text(draw, (35, 80), f"Tarih: {date_str}", f_sm, ink, lines)
        record_text(draw, (260, 80), f"Yer: {city}", f_sm, ink, lines)
        record_text(draw, (540, 80), f"Çek Seri No: {cheque_no}", f_sm, ink, lines)
        draw.rectangle((35, 118, 885, 228), outline=(140, 140, 140), width=1)
        record_text(draw, (48, 130), f"Ödenecek Kişi / Kurum: {payee}", f_sm, ink, lines)
        record_text(draw, (48, 162), f"Rakamla: {amount_str}", f_md, ink, lines)
        record_text(draw, (48, 194), f"Yazıyla: {words}", f_sm, ink, lines)
        record_text(draw, (35, 248), f"Hesap Sahibi: {drawer} (VKN: {vkn})", f_xs, ink, lines)
        record_text(draw, (35, 272), f"IBAN: {iban}", f_xs, ink, lines)
        draw_qr_box(draw, (790, 240, 882, 332), rng)
        record_text(draw, (600, 285), "Keşideci İmza:", f_xs, ink, lines)
        record_text(draw, (100, 374), micr, f_mono, ink, lines)
        img = embed_on_a4_scan(img, rng)

    else:
        # Test template (id=4): unseen corporate cheque style with top-right box and bottom grid
        draw.rectangle((10, 10, w - 10, h - 10), outline=(90, 90, 90), width=2)
        record_text(draw, (34, 28), bank, f_lg, ink, lines)
        record_text(draw, (34, 58), f"Şube: {branch}", f_xs, ink, lines)
        draw.rectangle((595, 24, 890, 112), outline=accent, width=2)
        record_text(draw, (610, 32), f"ÖDEME TUTARI", f_xs, accent, lines)
        record_text(draw, (610, 54), amount_str, f_md, ink, lines)
        record_text(draw, (610, 84), f"Tarih: {date_str}  ({city})", f_xs, ink, lines)
        record_text(draw, (34, 130), f"EMRİNE ÖDENECEK: {payee}", f_sm, ink, lines)
        record_text(draw, (34, 164), f"TUTAR YAZI İLE: {words}", f_sm, ink, lines)
        draw.line((34, 204, 886, 204), fill=accent, width=2)
        record_text(draw, (34, 222), f"Düzenleyen: {drawer}", f_sm, ink, lines)
        record_text(draw, (34, 248), f"Belge / Çek No: {cheque_no}   |   VKN: {vkn}", f_xs, ink, lines)
        record_text(draw, (34, 272), f"IBAN: {iban}", f_xs, ink, lines)
        draw.rectangle((665, 225, 880, 315), outline=(120, 120, 120), width=1)
        record_text(draw, (720, 234), "İMZA / KAŞE", f_xs, (100, 100, 100), lines)
        record_text(draw, (90, 376), micr, f_mono, ink, lines)

    return img, "\n".join(lines)


# ---------------------------------------------------------------------------
# Class 1: Promissory Note / Senet (5 distinct templates)
# ---------------------------------------------------------------------------
def generate_promissory_note(template_id: int, fm: FontManager, rng: random.Random) -> Tuple[Image.Image, str]:
    reg_p, bold_p = fm.pick_pair(rng)
    f_lg = fm.load(bold_p, 20)
    f_md = fm.load(bold_p, 15)
    f_sm = fm.load(reg_p, 13)
    f_xs = fm.load(reg_p, 11)

    city = rng.choice(CITIES)
    issue_date = random_date(rng, 2023, 2025)
    due_date = random_date(rng, 2025, 2027)
    amount_int = rng.choice([5000, 15000, 32500, 60000, 95000, 150000, 320000])
    amount_tl = f"{format_tr_currency(float(amount_int))} TL"
    words = f"YALNIZ {number_to_turkish_words(amount_int)} TÜRK LİRASI"
    creditor = rng.choice([rng.choice(COMPANIES), random_person(rng).upper()])
    debtor = random_person(rng).upper()
    guarantor = random_person(rng).upper()
    tckn = str(rng.randint(10000000000, 99999999999))
    addr = random_address(rng)
    note_no = f"SNT-{rng.randint(1000, 9999)}"
    reason = rng.choice(["Malen", "Nakden"])

    w, h = 920, 460
    img = make_paper_canvas(w, h, rng, tint="note")
    draw = ImageDraw.Draw(img)
    lines: List[str] = []
    ink = (25, 25, 25)
    border_c = rng.choice([(45, 70, 55), (60, 50, 40), (30, 50, 95), (70, 40, 40)])

    body_1 = f"İşbu emre muharrer senedim mukabilinde {due_date} tarihinde Sayın {creditor}"
    body_2 = f"veya emrühavalesine yukarıda yazılı {words} ödeyeceğim."
    body_3 = f"Bedeli {reason} ahzolunmuştur. İşbu bono vadesinde ödenmediği takdirde müteakip"
    body_4 = f"bonoların da muacceliyet kesbedeceğini, ihtilaf vukuunda {city} mahkemelerinin yetkili olduğunu kabul ederim."

    if template_id == 0:
        # Classic boxed Turkish promissory note
        draw.rectangle((16, 16, w - 16, h - 16), outline=border_c, width=3)
        cols = [(24, 210, "ÖDEME GÜNÜ", due_date), (210, 460, "TÜRK LİRASI", amount_tl),
                (460, 620, "KRŞ", "00"), (620, 896, "SENET NO", note_no)]
        for x1, x2, lbl, val in cols:
            draw.rectangle((x1, 24, x2, 82), outline=border_c, width=1)
            record_text(draw, (x1 + 8, 30), lbl, f_xs, border_c, lines)
            record_text(draw, (x1 + 8, 52), val, f_md, ink, lines)
        record_text(draw, (30, 102), body_1, f_sm, ink, lines)
        record_text(draw, (30, 124), body_2, f_sm, ink, lines)
        record_text(draw, (30, 148), body_3, f_xs, ink, lines)
        record_text(draw, (30, 168), body_4, f_xs, ink, lines)
        draw.line((24, 210, w - 24, 210), fill=border_c, width=1)
        record_text(draw, (30, 224), f"ÖDEYECEK (BORÇLU): {debtor}", f_sm, ink, lines)
        record_text(draw, (30, 248), f"T.C. KİMLİK NO: {tckn}", f_xs, ink, lines)
        record_text(draw, (30, 268), f"ADRES: {addr}", f_xs, ink, lines)
        record_text(draw, (30, 300), f"KEFİL: {guarantor}", f_sm, ink, lines)
        record_text(draw, (30, 345), f"DÜZENLEME YERİ / TARİHİ: {city} / {issue_date}", f_xs, ink, lines)
        draw.rectangle((620, 230, 745, 360), outline=(120, 120, 120), width=1)
        record_text(draw, (652, 240), "BORÇLU", f_xs, (90, 90, 90), lines)
        record_text(draw, (656, 258), "İMZA", f_xs, (90, 90, 90), lines)
        draw.rectangle((760, 230, 885, 360), outline=(120, 120, 120), width=1)
        record_text(draw, (798, 240), "KEFİL", f_xs, (90, 90, 90), lines)
        record_text(draw, (798, 258), "İMZA", f_xs, (90, 90, 90), lines)

    elif template_id == 1:
        # Scanned promissory note placed on A4 canvas
        draw.rectangle((18, 18, w - 18, h - 18), outline=ink, width=2)
        record_text(draw, (360, 28), "EMRE YAZILI SENET (BONO)", f_lg, border_c, lines)
        record_text(draw, (32, 66), f"Vade Tarihi: {due_date}", f_sm, ink, lines)
        record_text(draw, (320, 66), f"Düzenleme Tarihi: {issue_date}", f_sm, ink, lines)
        record_text(draw, (640, 66), f"Tutar: {amount_tl}", f_md, border_c, lines)
        draw.line((24, 96, w - 24, 96), fill=ink, width=1)
        record_text(draw, (32, 110), body_1, f_sm, ink, lines)
        record_text(draw, (32, 134), body_2, f_sm, ink, lines)
        record_text(draw, (32, 160), body_3, f_xs, ink, lines)
        record_text(draw, (32, 180), body_4, f_xs, ink, lines)
        record_text(draw, (32, 232), f"Borçlu Ad Soyad: {debtor}   |   TCKN: {tckn}", f_sm, ink, lines)
        record_text(draw, (32, 258), f"İkametgah: {addr}", f_xs, ink, lines)
        record_text(draw, (32, 288), f"Müteselsil Kefil: {guarantor}", f_sm, ink, lines)
        record_text(draw, (32, 320), f"No: {note_no}   |   Düzenleme Yeri: {city}", f_xs, ink, lines)
        draw.line((640, 375, 870, 375), fill=ink, width=1)
        record_text(draw, (710, 382), "Borçlu İmza", f_xs, ink, lines)
        img = embed_on_a4_scan(img, rng)

    elif template_id == 2:
        # Modern corporate banner bono
        draw.rectangle((0, 0, w, 64), fill=border_c)
        record_text(draw, (28, 18), "BONO / SENET BELGESİ", f_lg, (255, 255, 255), lines)
        record_text(draw, (650, 22), f"TUTAR: {amount_tl}", f_md, (255, 255, 255), lines)
        record_text(draw, (28, 82), f"Senet No: {note_no}   |   Vade: {due_date}   |   Düzenleme: {issue_date} ({city})", f_sm, ink, lines)
        record_text(draw, (28, 120), body_1, f_sm, ink, lines)
        record_text(draw, (28, 144), body_2, f_sm, ink, lines)
        record_text(draw, (28, 170), body_3, f_xs, ink, lines)
        record_text(draw, (28, 190), body_4, f_xs, ink, lines)
        draw.rectangle((28, 230, 560, 385), outline=(140, 140, 140), width=1)
        record_text(draw, (40, 242), "BORÇLU BİLGİLERİ", f_md, border_c, lines)
        record_text(draw, (40, 268), f"Ad Soyad: {debtor}", f_sm, ink, lines)
        record_text(draw, (40, 292), f"TCKN: {tckn}", f_xs, ink, lines)
        record_text(draw, (40, 314), f"Adres: {addr}", f_xs, ink, lines)
        record_text(draw, (40, 344), f"Kefil: {guarantor}", f_sm, ink, lines)
        draw.rectangle((600, 230, 890, 385), outline=(140, 140, 140), width=1)
        record_text(draw, (690, 244), "İMZA VE ONAY", f_xs, (80, 80, 80), lines)

    elif template_id == 3:
        # Validation template: side summary panel
        draw.rectangle((14, 14, 240, h - 14), fill=(235, 238, 242), outline=border_c, width=1)
        draw.rectangle((240, 14, w - 14, h - 14), outline=border_c, width=1)
        record_text(draw, (28, 32), "SENET ÖZETİ", f_md, border_c, lines)
        record_text(draw, (28, 72), f"No: {note_no}", f_sm, ink, lines)
        record_text(draw, (28, 104), f"Vade:\n{due_date}", f_sm, ink, lines)
        record_text(draw, (28, 158), f"Tutar:\n{amount_tl}", f_md, ink, lines)
        record_text(draw, (28, 218), f"Düzenleme:\n{issue_date}", f_xs, ink, lines)
        record_text(draw, (28, 264), f"Yer: {city}", f_xs, ink, lines)
        record_text(draw, (260, 34), "EMRE MUHARRER SENET", f_lg, border_c, lines)
        record_text(draw, (260, 80), body_1, f_xs, ink, lines)
        record_text(draw, (260, 102), body_2, f_xs, ink, lines)
        record_text(draw, (260, 126), body_3, f_xs, ink, lines)
        record_text(draw, (260, 146), body_4, f_xs, ink, lines)
        record_text(draw, (260, 200), f"Ödeyecek: {debtor} (TCKN: {tckn})", f_sm, ink, lines)
        record_text(draw, (260, 226), f"Adres: {addr}", f_xs, ink, lines)
        record_text(draw, (260, 256), f"Kefil: {guarantor}", f_sm, ink, lines)
        record_text(draw, (650, 355), "Borçlu / Kefil İmza", f_xs, ink, lines)
        draw.line((610, 348, 860, 348), fill=ink, width=1)

    else:
        # Test template (id=4): unseen full-A4 scanned bono form
        img = make_paper_canvas(820, 1100, rng, tint="white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((45, 70, 775, 560), outline=border_c, width=2)
        record_text(draw, (280, 90), "SENET (EMRE YAZILI BONO)", f_lg, border_c, lines)
        draw.line((45, 130, 775, 130), fill=border_c, width=1)
        record_text(draw, (65, 146), f"Vade: {due_date}     |     No: {note_no}     |     Tutar: {amount_tl}", f_md, ink, lines)
        record_text(draw, (65, 190), body_1, f_xs, ink, lines)
        record_text(draw, (65, 212), body_2, f_xs, ink, lines)
        record_text(draw, (65, 236), body_3, f_xs, ink, lines)
        record_text(draw, (65, 258), body_4, f_xs, ink, lines)
        draw.line((65, 305, 755, 305), fill=(150, 150, 150), width=1)
        record_text(draw, (65, 322), f"ÖDEYECEK: {debtor}", f_sm, ink, lines)
        record_text(draw, (65, 348), f"TCKN: {tckn}", f_xs, ink, lines)
        record_text(draw, (65, 370), f"ADRES: {addr}", f_xs, ink, lines)
        record_text(draw, (65, 400), f"KEFİL: {guarantor}", f_sm, ink, lines)
        record_text(draw, (65, 434), f"Düzenleme Yeri ve Tarihi: {city}, {issue_date}", f_xs, ink, lines)
        record_text(draw, (560, 480), "İmza (Borçlu)", f_xs, ink, lines)
        draw.line((520, 472, 730, 472), fill=ink, width=1)

    return img, "\n".join(lines)


# ---------------------------------------------------------------------------
# Class 2: Invoice / Fatura (5 distinct templates)
# ---------------------------------------------------------------------------
def generate_invoice(template_id: int, fm: FontManager, rng: random.Random) -> Tuple[Image.Image, str]:
    reg_p, bold_p = fm.pick_pair(rng)
    f_xl = fm.load(bold_p, 22)
    f_md = fm.load(bold_p, 15)
    f_sm = fm.load(reg_p, 13)
    f_xs = fm.load(reg_p, 11)

    seller = rng.choice(COMPANIES)
    buyer = rng.choice([c for c in COMPANIES if c != seller])
    seller_addr = random_address(rng)
    buyer_addr = random_address(rng)
    seller_vkn = str(rng.randint(1000000000, 9999999999))
    buyer_vkn = str(rng.randint(1000000000, 9999999999))
    tax_off = rng.choice(TAX_OFFICES)
    inv_no = f"GIB2026{rng.randint(100000000, 999999999)}"
    inv_date = random_date(rng)
    ettn = f"{rng.randint(10000000,99999999):08x}-{rng.randint(1000,9999):04x}-4a2b-8f1c-{rng.randint(100000000000,999999999999):012x}"
    scenario = rng.choice(["TİCARİ FATURA", "TEMEL FATURA", "EARSIVFATURA"])
    doc_title = rng.choice(["e-ARŞİV FATURA", "e-FATURA", "SATIŞ FATURASI"])

    n_rows = rng.randint(2, 5)
    chosen = rng.sample(ITEMS, k=n_rows)
    item_rows = []
    subtotal = 0.0
    for idx, (name, unit) in enumerate(chosen, start=1):
        qty = rng.randint(1, 15)
        unit_price = rng.choice([250, 480, 1200, 3500, 8400, 15000])
        line_total = float(qty * unit_price)
        subtotal += line_total
        item_rows.append((str(idx), name, f"{qty} {unit}", f"{format_tr_currency(unit_price)} TL", "%20", f"{format_tr_currency(line_total)} TL"))

    kdv = subtotal * 0.20
    grand_total = subtotal + kdv

    w, h = 820, 1120
    img = make_paper_canvas(w, h, rng, tint="white")
    draw = ImageDraw.Draw(img)
    lines: List[str] = []
    ink = (25, 25, 25)
    accent = rng.choice([(25, 75, 145), (170, 45, 35), (30, 100, 85), (55, 55, 65)])

    if template_id == 0:
        # Standard GIB e-Arşiv style with center title + right QR
        record_text(draw, (40, 40), seller, f_md, accent, lines)
        record_text(draw, (40, 66), seller_addr, f_xs, ink, lines)
        record_text(draw, (40, 84), f"Vergi Dairesi: {tax_off}   VKN: {seller_vkn}", f_xs, ink, lines)
        record_text(draw, (330, 145), doc_title, f_xl, ink, lines)
        draw_qr_box(draw, (655, 35, 775, 155), rng)
        draw.line((35, 185, 785, 185), fill=ink, width=2)
        record_text(draw, (40, 205), "SAYIN", f_md, ink, lines)
        record_text(draw, (40, 230), buyer, f_sm, ink, lines)
        record_text(draw, (40, 250), buyer_addr, f_xs, ink, lines)
        record_text(draw, (40, 270), f"VKN: {buyer_vkn}", f_xs, ink, lines)

        meta = [("Senaryo:", scenario), ("Fatura Tipi:", "SATIŞ"), ("Fatura No:", inv_no), ("Fatura Tarihi:", inv_date)]
        my = 200
        for k, v in meta:
            draw.rectangle((470, my, 610, my + 24), outline=ink, width=1)
            draw.rectangle((610, my, 780, my + 24), outline=ink, width=1)
            record_text(draw, (476, my + 5), k, f_xs, ink, lines)
            record_text(draw, (616, my + 5), v, f_xs, ink, lines)
            my += 24
        record_text(draw, (40, 315), f"ETTN: {ettn}", f_xs, ink, lines)
        table_y = 360

    elif template_id == 1:
        # Left-aligned modern colored header bar
        draw.rectangle((0, 0, w, 105), fill=accent)
        record_text(draw, (40, 24), seller, f_xl, (255, 255, 255), lines)
        record_text(draw, (40, 56), f"{seller_addr} | VKN: {seller_vkn}", f_xs, (235, 235, 235), lines)
        record_text(draw, (585, 32), doc_title, f_md, (255, 255, 255), lines)
        record_text(draw, (40, 128), f"Alıcı: {buyer}", f_md, ink, lines)
        record_text(draw, (40, 154), f"Adres: {buyer_addr}", f_xs, ink, lines)
        record_text(draw, (40, 174), f"Vergi Dairesi / VKN: {tax_off} / {buyer_vkn}", f_xs, ink, lines)
        record_text(draw, (490, 128), f"Belge No: {inv_no}", f_sm, ink, lines)
        record_text(draw, (490, 152), f"Tarih: {inv_date}", f_sm, ink, lines)
        record_text(draw, (490, 174), f"Senaryo: {scenario}", f_xs, ink, lines)
        table_y = 240

    elif template_id == 2:
        # Classic printed (matbu) bordered invoice
        draw.rectangle((25, 25, w - 25, h - 25), outline=ink, width=2)
        record_text(draw, (45, 42), doc_title, f_xl, accent, lines)
        record_text(draw, (45, 76), f"Seri/Sıra No: {inv_no}", f_sm, ink, lines)
        record_text(draw, (45, 98), f"Düzenleme Tarihi: {inv_date}", f_sm, ink, lines)
        record_text(draw, (430, 42), seller, f_md, ink, lines)
        record_text(draw, (430, 66), seller_addr, f_xs, ink, lines)
        record_text(draw, (430, 86), f"{tax_off}  VKN: {seller_vkn}", f_xs, ink, lines)
        draw.rectangle((40, 140, 780, 235), outline=(120, 120, 120), width=1)
        record_text(draw, (52, 152), f"Müşteri Unvanı: {buyer}", f_sm, ink, lines)
        record_text(draw, (52, 176), f"Müşteri Adresi: {buyer_addr}", f_xs, ink, lines)
        record_text(draw, (52, 198), f"Müşteri VKN: {buyer_vkn}", f_xs, ink, lines)
        table_y = 270

    elif template_id == 3:
        # Validation template: minimalist service invoice (visually close to bank slip / receipt)
        record_text(draw, (45, 45), doc_title, f_xl, ink, lines)
        record_text(draw, (530, 50), f"Tarih: {inv_date}", f_sm, ink, lines)
        record_text(draw, (530, 72), f"Fatura No: {inv_no}", f_sm, ink, lines)
        draw.line((45, 108, 775, 108), fill=(180, 180, 180), width=1)
        record_text(draw, (45, 124), f"SATICI: {seller}", f_sm, ink, lines)
        record_text(draw, (45, 144), f"{seller_addr} | VKN: {seller_vkn}", f_xs, ink, lines)
        record_text(draw, (45, 180), f"ALICI: {buyer}", f_sm, ink, lines)
        record_text(draw, (45, 200), f"{buyer_addr} | VKN: {buyer_vkn}", f_xs, ink, lines)
        record_text(draw, (45, 224), f"ETTN: {ettn}", f_xs, ink, lines)
        table_y = 275

    else:
        # Test template (id=4): unseen dual-card corporate invoice with bottom QR
        record_text(draw, (310, 35), doc_title, f_xl, accent, lines)
        draw.rectangle((40, 80, 395, 215), outline=accent, width=1)
        record_text(draw, (52, 90), "DÜZENLEYEN", f_xs, accent, lines)
        record_text(draw, (52, 110), seller, f_sm, ink, lines)
        record_text(draw, (52, 134), seller_addr, f_xs, ink, lines)
        record_text(draw, (52, 160), f"{tax_off} - VKN: {seller_vkn}", f_xs, ink, lines)
        draw.rectangle((425, 80, 780, 215), outline=accent, width=1)
        record_text(draw, (437, 90), "ALICI / MÜŞTERİ", f_xs, accent, lines)
        record_text(draw, (437, 110), buyer, f_sm, ink, lines)
        record_text(draw, (437, 134), buyer_addr, f_xs, ink, lines)
        record_text(draw, (437, 160), f"VKN: {buyer_vkn}", f_xs, ink, lines)
        record_text(draw, (40, 232), f"Fatura No: {inv_no}   |   Tarih: {inv_date}   |   Senaryo: {scenario}", f_xs, ink, lines)
        draw_qr_box(draw, (45, 860, 155, 970), rng)
        table_y = 275

    # Shared line-item table across templates (with varied styling)
    headers = ["No", "Mal / Hizmet", "Miktar", "Birim Fiyat", "KDV", "Tutar"]
    col_x = [40, 80, 360, 450, 580, 640, 780]
    header_fill = accent if template_id in (1, 4) else (235, 238, 242)
    header_text_c = (255, 255, 255) if template_id in (1, 4) else ink
    draw.rectangle((col_x[0], table_y, col_x[-1], table_y + 30), fill=header_fill, outline=ink, width=1)
    for i, h_txt in enumerate(headers):
        record_text(draw, (col_x[i] + 6, table_y + 8), h_txt, f_xs, header_text_c, lines)

    ry = table_y + 30
    for row in item_rows:
        draw.rectangle((col_x[0], ry, col_x[-1], ry + 28), outline=(170, 170, 170), width=1)
        for i, val in enumerate(row):
            record_text(draw, (col_x[i] + 6, ry + 7), val, f_xs, ink, lines)
        ry += 28

    # Totals summary
    ty = ry + 28
    totals = [
        ("Mal Hizmet Toplam Tutarı (KDV Matrahı):", f"{format_tr_currency(subtotal)} TL"),
        ("Hesaplanan KDV (%20):", f"{format_tr_currency(kdv)} TL"),
        ("Vergiler Dahil Toplam Tutar:", f"{format_tr_currency(grand_total)} TL"),
        ("Ödenecek Tutar:", f"{format_tr_currency(grand_total)} TL"),
    ]
    for lbl, val in totals:
        draw.rectangle((420, ty, 645, ty + 26), outline=(140, 140, 140), width=1)
        draw.rectangle((645, ty, 780, ty + 26), outline=(140, 140, 140), width=1)
        record_text(draw, (426, ty + 6), lbl, f_xs, ink, lines)
        record_text(draw, (652, ty + 6), val, f_xs, ink, lines)
        ty += 26

    record_text(draw, (40, ty + 24), f"Yalnız: {number_to_turkish_words(int(round(grand_total)))} TÜRK LİRASI", f_xs, ink, lines)
    return img, "\n".join(lines)


# ---------------------------------------------------------------------------
# Class 3: Receipt / Makbuz & Fiş (5 distinct templates)
# ---------------------------------------------------------------------------
def generate_receipt(template_id: int, fm: FontManager, rng: random.Random) -> Tuple[Image.Image, str]:
    reg_p, bold_p = fm.pick_pair(rng)
    f_lg = fm.load(bold_p, 20)
    f_md = fm.load(bold_p, 15)
    f_sm = fm.load(reg_p, 13)
    f_xs = fm.load(reg_p, 11)
    f_mono = fm.get("mono", 14, rng)

    company = rng.choice(COMPANIES)
    person = random_person(rng)
    addr = random_address(rng)
    date_str = random_date(rng)
    time_str = f"{rng.randint(8,21):02d}:{rng.randint(0,59):02d}"
    receipt_no = str(rng.randint(10000, 99999))
    pay_method = rng.choice(["NAKİT", "KREDİ KARTI", "HAVALE / EFT"])
    ink = (25, 25, 25)
    lines: List[str] = []

    if template_id in (0, 3):
        # Narrow thermal POS receipt (template 0 = train, template 3 = val)
        w, h = 420, 820
        img = make_paper_canvas(w, h, rng, tint="white")
        draw = ImageDraw.Draw(img)
        y = 26
        record_text(draw, (45, y), company.upper()[:30], f_md, ink, lines); y += 26
        record_text(draw, (35, y), addr[:42], f_xs, ink, lines); y += 20
        record_text(draw, (35, y), f"V.D.: {rng.choice(TAX_OFFICES)}  VN:{rng.randint(1000000000,9999999999)}", f_xs, ink, lines); y += 24
        if template_id == 0:
            record_text(draw, (35, y), f"TARİH: {date_str}    SAAT: {time_str}", f_mono, ink, lines); y += 22
            record_text(draw, (35, y), f"FİŞ NO: {receipt_no}", f_mono, ink, lines); y += 26
        else:
            record_text(draw, (95, y), "PERAKENDE SATIŞ FİŞİ", f_md, ink, lines); y += 24
            record_text(draw, (35, y), f"{date_str}  {time_str}   NO:{receipt_no}", f_mono, ink, lines); y += 24
        draw.line((25, y, w - 25, y), fill=ink, width=1); y += 14

        chosen = rng.sample(RETAIL_ITEMS, k=rng.randint(4, 8))
        total = 0.0
        for item in chosen:
            price = round(rng.uniform(12.5, 245.0), 2)
            total += price
            record_text(draw, (28, y), f"{item:<20} %10  *{format_tr_currency(price)}", f_mono, ink, lines)
            y += 24

        kdv = total * 0.10
        y += 8
        draw.line((25, y, w - 25, y), fill=ink, width=1); y += 14
        record_text(draw, (28, y), f"TOPKDV                 *{format_tr_currency(kdv)}", f_mono, ink, lines); y += 24
        record_text(draw, (28, y), f"TOPLAM                 *{format_tr_currency(total)}", f_md, ink, lines); y += 30
        record_text(draw, (28, y), f"ÖDEME: {pay_method}", f_mono, ink, lines); y += 26
        record_text(draw, (28, y), f"EKÜ NO: 0001   Z NO: {rng.randint(100,999)}", f_xs, ink, lines); y += 24
        record_text(draw, (85, y), "TEŞEKKÜR EDERİZ", f_sm, ink, lines); y += 28
        draw_barcode(draw, (70, y, 350, y + 48), rng)
        return img, "\n".join(lines)

    # A4 / A5 Tahsilat & Ödeme Makbuzu (deliberate visual overlap with Invoice & Bank_Slip)
    amount_val = float(rng.choice([1250, 3400, 6800, 12500, 27000, 45000]))
    amount_str = f"{format_tr_currency(amount_val)} TL"
    words = f"YALNIZ {number_to_turkish_words(int(amount_val))} TÜRK LİRASI"
    desc = rng.choice(TRANSFER_DESCRIPTIONS)
    accent = rng.choice([(35, 95, 75), (45, 70, 125), (110, 65, 30)])

    if template_id == 1:
        # A5 landscape Tahsilat Makbuzu
        w, h = 860, 560
        img = make_paper_canvas(w, h, rng, tint="white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((18, 18, w - 18, h - 18), outline=accent, width=2)
        record_text(draw, (34, 34), company, f_md, accent, lines)
        record_text(draw, (34, 58), addr, f_xs, ink, lines)
        record_text(draw, (570, 36), "TAHSİLAT MAKBUZU", f_lg, accent, lines)
        record_text(draw, (570, 68), f"Makbuz No: MKB-{receipt_no}", f_sm, ink, lines)
        record_text(draw, (570, 90), f"Tarih: {date_str}", f_sm, ink, lines)
        draw.line((24, 124, w - 24, 124), fill=accent, width=1)
        record_text(draw, (34, 144), f"Sayın {person}'den {desc} karşılığı aşağıda belirtilen tutar tahsil edilmiştir.", f_sm, ink, lines)
        draw.rectangle((34, 188, w - 34, 290), outline=(140, 140, 140), width=1)
        record_text(draw, (48, 202), f"Ödeme Türü: {pay_method}", f_sm, ink, lines)
        record_text(draw, (48, 232), f"Tahsil Edilen Tutar: {amount_str}", f_md, ink, lines)
        record_text(draw, (48, 260), f"Yazı ile: {words}", f_xs, ink, lines)
        record_text(draw, (48, 330), "MALİ DEĞERİ YOKTUR - BİLGİLENDİRME VE TAHSİLAT BELGESİDİR", f_xs, (90, 90, 90), lines)
        record_text(draw, (80, 440), "Teslim Eden (İmza)", f_xs, ink, lines)
        record_text(draw, (600, 440), "Tahsil Eden (Kaşe / İmza)", f_xs, ink, lines)
        draw.line((50, 430, 260, 430), fill=ink, width=1)
        draw.line((570, 430, 790, 430), fill=ink, width=1)

    elif template_id == 2:
        # A4 corporate Ödeme Makbuzu (visually overlaps with Invoice & Bank_Slip)
        w, h = 820, 1120
        img = make_paper_canvas(w, h, rng, tint="white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, w, 96), fill=accent)
        record_text(draw, (40, 24), company, f_lg, (255, 255, 255), lines)
        record_text(draw, (40, 56), addr, f_xs, (235, 235, 235), lines)
        record_text(draw, (570, 32), "ÖDEME MAKBUZU", f_md, (255, 255, 255), lines)
        record_text(draw, (40, 128), f"Makbuz No: {receipt_no}", f_sm, ink, lines)
        record_text(draw, (540, 128), f"Tarih / Saat: {date_str} {time_str}", f_sm, ink, lines)
        rows = [
            ("Ödemeyi Yapan", person),
            ("Kurum / Firma", company),
            ("Ödeme Yöntemi", pay_method),
            ("Açıklama", desc),
            ("Tutar (Rakamla)", amount_str),
            ("Tutar (Yazıyla)", words),
        ]
        y = 185
        for k, v in rows:
            draw.rectangle((40, y, 260, y + 36), fill=(242, 245, 248), outline=(170, 170, 170), width=1)
            draw.rectangle((260, y, 780, y + 36), outline=(170, 170, 170), width=1)
            record_text(draw, (50, y + 10), k, f_xs, ink, lines)
            record_text(draw, (272, y + 10), v, f_sm, ink, lines)
            y += 36
        record_text(draw, (40, y + 40), "Yukarıda dökümü bulunan meblağ eksiksiz olarak teslim alınmıştır.", f_sm, ink, lines)
        record_text(draw, (560, y + 130), "Yetkili Kaşe ve İmza", f_xs, ink, lines)
        draw.line((520, y + 120, 760, y + 120), fill=ink, width=1)

    else:
        # Test template (id=4): unseen A4 Kasa Alındı Makbuzu with top-centered title
        w, h = 820, 1100
        img = make_paper_canvas(w, h, rng, tint="white")
        draw = ImageDraw.Draw(img)
        record_text(draw, (275, 48), "KASA TAHSİLAT MAKBUZU", f_lg, ink, lines)
        draw.line((45, 86, 775, 86), fill=ink, width=2)
        record_text(draw, (45, 108), f"Kurum: {company}", f_sm, ink, lines)
        record_text(draw, (45, 130), f"Adres: {addr}", f_xs, ink, lines)
        record_text(draw, (550, 108), f"Belge No: MK-{receipt_no}", f_sm, ink, lines)
        record_text(draw, (550, 130), f"Tarih: {date_str}", f_sm, ink, lines)
        draw.rectangle((45, 185, 775, 385), outline=(120, 120, 120), width=1)
        record_text(draw, (60, 205), f"Müşteri / Ödeyen: {person}", f_sm, ink, lines)
        record_text(draw, (60, 238), f"İşlem Açıklaması: {desc}", f_sm, ink, lines)
        record_text(draw, (60, 271), f"Tahsilat Şekli: {pay_method}", f_sm, ink, lines)
        record_text(draw, (60, 304), f"Alınan Tutar: {amount_str}", f_md, accent, lines)
        record_text(draw, (60, 338), f"Yazı ile: {words}", f_xs, ink, lines)
        record_text(draw, (45, 420), "İşbu makbuz muhasebe kayıtlarına esas teşkil etmek üzere düzenlenmiştir.", f_xs, ink, lines)
        record_text(draw, (580, 520), "Veznedar / İmza", f_xs, ink, lines)

    return img, "\n".join(lines)


# ---------------------------------------------------------------------------
# Class 4: Bank Slip / Banka Dekontu (5 distinct templates)
# ---------------------------------------------------------------------------
def generate_bank_slip(template_id: int, fm: FontManager, rng: random.Random) -> Tuple[Image.Image, str]:
    reg_p, bold_p = fm.pick_pair(rng)
    f_xl = fm.load(bold_p, 20)
    f_md = fm.load(bold_p, 15)
    f_sm = fm.load(reg_p, 13)
    f_xs = fm.load(reg_p, 11)

    bank = rng.choice(BANKS)
    branch = f"{rng.choice(DISTRICTS)} Şubesi ({rng.randint(100, 999)})"
    tx_type = rng.choice(["FAST PARA TRANSFERİ", "EFT İŞLEMİ", "HAVALE İŞLEMİ", "FATURA ÖDEME"])
    sender = rng.choice([random_person(rng).upper(), rng.choice(COMPANIES)])
    receiver = rng.choice([random_person(rng).upper(), rng.choice(COMPANIES)])
    sender_iban = random_iban(rng)
    receiver_iban = random_iban(rng)
    date_str = random_date(rng)
    time_str = f"{rng.randint(8,22):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}"
    ref_no = f"REF{rng.randint(100000000, 999999999)}"
    sorgu_no = str(rng.randint(100000000000, 999999999999))
    amount = float(rng.choice([450, 1250, 3750, 8900, 14500, 32000, 67500]))
    fee = rng.choice([0.0, 4.43, 6.39, 12.80])
    desc = rng.choice(TRANSFER_DESCRIPTIONS)

    w, h = 820, 1120
    img = make_paper_canvas(w, h, rng, tint="white")
    draw = ImageDraw.Draw(img)
    lines: List[str] = []
    ink = (25, 25, 25)
    accent = rng.choice([(180, 25, 35), (20, 70, 140), (0, 115, 75), (30, 50, 100), (210, 130, 10)])

    kv_rows = [
        ("İşlem Türü", tx_type),
        ("İşlem Tarihi / Saati", f"{date_str} - {time_str}"),
        ("Referans / Sorgu No", f"{ref_no} / {sorgu_no}"),
        ("Gönderen Ad Soyad / Unvan", sender),
        ("Gönderen IBAN", sender_iban),
        ("Alıcı Ad Soyad / Unvan", receiver),
        ("Alıcı IBAN", receiver_iban),
        ("İşlem Tutarı", f"{format_tr_currency(amount)} TL"),
        ("İşlem Ücreti + BSMV", f"{format_tr_currency(fee)} TL"),
        ("Toplam Kesilen Tutar", f"{format_tr_currency(amount + fee)} TL"),
        ("Açıklama", desc),
    ]

    if template_id == 0:
        # Classic bank letterhead + key-value grid
        record_text(draw, (40, 40), bank, f_xl, accent, lines)
        record_text(draw, (40, 70), f"Şube: {branch}", f_xs, ink, lines)
        record_text(draw, (600, 44), "İŞLEM DEKONTU", f_md, accent, lines)
        draw.line((40, 100, 780, 100), fill=accent, width=3)
        y = 130
        for k, v in kv_rows:
            draw.rectangle((40, y, 290, y + 34), fill=(244, 246, 250), outline=(180, 180, 180), width=1)
            draw.rectangle((290, y, 780, y + 34), outline=(180, 180, 180), width=1)
            record_text(draw, (50, y + 9), k, f_xs, ink, lines)
            record_text(draw, (302, y + 9), v, f_sm, ink, lines)
            y += 34
        footer_y = y + 40

    elif template_id == 1:
        # Modern digital banking PDF with top accent banner + two-card sender/receiver
        draw.rectangle((0, 0, w, 92), fill=accent)
        record_text(draw, (40, 22), bank, f_xl, (255, 255, 255), lines)
        record_text(draw, (40, 52), "İnternet / Mobil Bankacılık Dekontu", f_xs, (240, 240, 240), lines)
        record_text(draw, (590, 32), f"Tarih: {date_str}", f_sm, (255, 255, 255), lines)

        draw.rectangle((40, 120, 395, 250), outline=(180, 180, 180), width=1)
        record_text(draw, (52, 130), "GÖNDEREN HESAP", f_xs, accent, lines)
        record_text(draw, (52, 154), sender, f_sm, ink, lines)
        record_text(draw, (52, 180), sender_iban, f_xs, ink, lines)
        record_text(draw, (52, 206), f"Şube: {branch}", f_xs, ink, lines)

        draw.rectangle((425, 120, 780, 250), outline=(180, 180, 180), width=1)
        record_text(draw, (437, 130), "ALICI HESAP", f_xs, accent, lines)
        record_text(draw, (437, 154), receiver, f_sm, ink, lines)
        record_text(draw, (437, 180), receiver_iban, f_xs, ink, lines)

        y = 280
        for k, v in kv_rows[:3] + kv_rows[7:]:
            record_text(draw, (45, y), f"{k}:", f_sm, (80, 80, 80), lines)
            record_text(draw, (280, y), v, f_sm, ink, lines)
            draw.line((45, y + 26, 775, y + 26), fill=(220, 220, 220), width=1)
            y += 36
        footer_y = y + 35

    elif template_id == 2:
        # Compact horizontal bank slip positioned on A4
        draw.rectangle((35, 50, 785, 620), outline=ink, width=2)
        record_text(draw, (55, 70), f"{bank}  -  DEKONT", f_md, accent, lines)
        record_text(draw, (55, 96), f"Şube: {branch}   |   Referans: {ref_no}   |   Tarih: {date_str} {time_str}", f_xs, ink, lines)
        draw.line((35, 124, 785, 124), fill=ink, width=1)
        y = 144
        for k, v in kv_rows:
            record_text(draw, (55, y), f"{k:<26}: {v}", f_xs, ink, lines)
            y += 32
        footer_y = 650

    elif template_id == 3:
        # Validation template: minimalist borderless summary (visually overlaps with Invoice/Receipt)
        record_text(draw, (45, 45), bank, f_xl, ink, lines)
        record_text(draw, (45, 75), "BANKA İŞLEM DEKONTU", f_md, accent, lines)
        record_text(draw, (540, 48), f"Sorgu No: {sorgu_no}", f_xs, ink, lines)
        record_text(draw, (540, 68), f"Tarih: {date_str} {time_str}", f_xs, ink, lines)
        draw.line((45, 108, 775, 108), fill=(180, 180, 180), width=1)
        y = 132
        for k, v in kv_rows:
            record_text(draw, (45, y), k, f_xs, (90, 90, 90), lines)
            record_text(draw, (285, y), v, f_sm, ink, lines)
            y += 32
        draw_qr_box(draw, (660, 560, 765, 665), rng)
        footer_y = y + 50

    else:
        # Test template (id=4): unseen dark-header summary + boxed amount highlight
        draw.rectangle((40, 40, 780, 115), fill=(35, 42, 56))
        record_text(draw, (58, 55), bank, f_xl, (255, 255, 255), lines)
        record_text(draw, (58, 84), f"HESAP HAREKETİ / {tx_type} DEKONTU", f_xs, (220, 225, 235), lines)
        draw.rectangle((40, 135, 780, 210), fill=(244, 247, 252), outline=accent, width=2)
        record_text(draw, (60, 148), "İŞLEM TUTARI", f_xs, accent, lines)
        record_text(draw, (60, 170), f"{format_tr_currency(amount)} TL", f_xl, ink, lines)
        record_text(draw, (470, 152), f"Tarih: {date_str} {time_str}", f_xs, ink, lines)
        record_text(draw, (470, 176), f"Ref: {ref_no}", f_xs, ink, lines)
        y = 240
        for k, v in kv_rows:
            record_text(draw, (50, y), f"{k}:", f_xs, (80, 80, 80), lines)
            record_text(draw, (280, y), v, f_sm, ink, lines)
            draw.line((50, y + 24, 770, y + 24), fill=(230, 230, 230), width=1)
            y += 34
        footer_y = y + 35

    record_text(
        draw,
        (40, min(footer_y, 1020)),
        "Bu belge elektronik ortamda üretilmiş olup banka kayıtlarına göre geçerlidir. Mersis No: 0123456789000012",
        f_xs,
        (100, 100, 100),
        lines,
    )
    return img, "\n".join(lines)


# ---------------------------------------------------------------------------
# Dataset generation driver
# ---------------------------------------------------------------------------
GENERATORS = {
    "Cheque": generate_cheque,
    "Promissory_Note": generate_promissory_note,
    "Invoice": generate_invoice,
    "Receipt": generate_receipt,
    "Bank_Slip": generate_bank_slip,
}

# Template-disjoint splits to prevent layout leakage (SRS Section 4.1.3 & 7.4)
SPLIT_TEMPLATES = {
    "train": [0, 1, 2],
    "val": [3],
    "test": [4],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate template-disjoint synthetic Turkish financial documents.")
    parser.add_argument("--output-dir", default="data/synthetic_pilot", help="Output dataset root directory.")
    parser.add_argument("--samples-per-class", type=int, default=200, help="Total images per class (default: 200).")
    parser.add_argument("--ocr-noise", type=float, default=0.015, help="Simulated OCR character noise rate (default: 0.015).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    fm = FontManager()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    n_total = args.samples_per_class
    n_val = max(1, int(round(n_total * 0.15)))
    n_test = max(1, int(round(n_total * 0.15)))
    n_train = n_total - n_val - n_test
    split_counts = {"train": n_train, "val": n_val, "test": n_test}

    print(f"[INFO] Generating {n_total} samples/class ({n_total * len(config.CLASSES)} total)")
    print(f"[INFO] Per-class split (template-disjoint): {split_counts}")

    split_records: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}

    for label_idx, cls_name in enumerate(config.CLASSES):
        gen_fn = GENERATORS[cls_name]
        for split_name, count in split_counts.items():
            tpl_pool = SPLIT_TEMPLATES[split_name]
            img_dir = out_root / "images" / split_name / cls_name
            img_dir.mkdir(parents=True, exist_ok=True)

            for i in range(count):
                tpl_id = tpl_pool[i % len(tpl_pool)]
                img_pil, clean_text = gen_fn(tpl_id, fm, rng)
                img_pil = apply_scan_degradation(img_pil, rng)
                noisy_text = inject_ocr_noise(clean_text, args.ocr_noise, rng)

                filename = f"{cls_name.lower()}_{split_name}_t{tpl_id}_{i:04d}.png"
                img_path = img_dir / filename
                img_pil.save(img_path, format="PNG")

                split_records[split_name].append({
                    "image_path": str(img_path.as_posix()),
                    "text": noisy_text,
                    "clean_text": clean_text,
                    "label": label_idx,
                    "class_name": cls_name,
                    "template_id": tpl_id,
                    "split": split_name,
                })

        print(f"[OK] Finished class '{cls_name}' ({n_total} images)")

    for split_name, records in split_records.items():
        rng.shuffle(records)
        jsonl_path = out_root / f"metadata_{split_name}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[INFO] Saved {len(records)} records -> {jsonl_path}")

    class_map_path = out_root / "class_map.json"
    class_map_path.write_text(
        json.dumps({i: name for i, name in enumerate(config.CLASSES)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[DONE] Dataset ready at: {out_root.resolve()}")


if __name__ == "__main__":
    main()