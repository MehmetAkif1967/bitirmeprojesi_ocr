"""Türkçe çek, senet, makbuz ve banka dekontu için sentetik belge üretir.

Bütün kişi, banka, hesap ve tutar bilgileri uydurmadır. IBAN'lar "TR00" ile,
kimlik numaraları "0" ile başlatılarak bilerek geçersiz üretilir.
Çıktı: goruntuler/<kume>/, etiketler/<kume>/ (YOLO: 0 el_yazisi, 1 imza), belgeler.jsonl
El yazısı tipleri kümeler arasında paylaşılmaz (yazar bazlı ayrıma benzetim).

Kullanım: python uret_sentetik.py --adet 300 --cikti ../veri_seti
"""
import argparse, json, random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path("C:/Windows/Fonts")
EL = {"train": ["segoesc.ttf", "segoescb.ttf", "MISTRAL.TTF", "comici.ttf"],
      "val": ["Inkfree.ttf"], "test": ["segoepr.ttf"]}
BASILI = [("arial.ttf", "arialbd.ttf"), ("times.ttf", "timesbd.ttf"), ("calibri.ttf", "calibrib.ttf"),
          ("verdana.ttf", "verdanab.ttf"), ("tahoma.ttf", "tahomabd.ttf")]
TURLER = ["cek", "senet", "makbuz", "dekont"]
AD = "Ahmet Ayşe Mehmet Zeynep Çağrı İrem Gökhan Şule Ömer Büşra Ufuk Tuğba Hakan Elif İsmail Özlem Yiğit Gülşen Barış Işıl".split()
SOYAD = "Yılmaz Öztürk Çelik Şahin Aydın Güneş Doğan Kılıç Arslan Koç İnce Uğur Ağaoğlu Çınar Ünal Işık Bayrak Söğüt".split()
SEHIR = "Ankara İstanbul İzmir Eskişehir Muğla Iğdır Şanlıurfa Çorum Kütahya Bursa Niğde Ağrı".split()
BANKA = ["Örnek Bank", "Deneme Bankası", "Kurgu Bank", "Anadolu Test Bankası", "Misal Bankası"]
FIRMA = ["Çınar Yapı Ltd. Şti.", "Güneş Gıda A.Ş.", "Işık Kırtasiye", "Öz Şahin Nakliyat", "Doğa Tarım Ltd. Şti.", "Uğur Elektrik"]
NEDEN = ["kira bedeli", "malzeme bedeli", "aidat ödemesi", "hizmet bedeli", "kurs ücreti", "nakliye ücreti", "sipariş ödemesi"]
MUREKKEP = [(25, 35, 120), (15, 15, 25), (20, 60, 150), (40, 40, 60)]


def yaziyla(n):
    b = ["", "Bir", "İki", "Üç", "Dört", "Beş", "Altı", "Yedi", "Sekiz", "Dokuz"]
    o = ["", "On", "Yirmi", "Otuz", "Kırk", "Elli", "Altmış", "Yetmiş", "Seksen", "Doksan"]
    def uc(k):
        y = k // 100
        return ("" if y == 0 else "Yüz" if y == 1 else b[y] + "yüz") + o[k // 10 % 10] + b[k % 10]
    bin_, kalan = divmod(n, 1000)
    return ("" if bin_ == 0 else "Bin" if bin_ == 1 else uc(bin_) + "bin") + uc(kalan)


class Belge:
    def __init__(s, r, w, h, zemin, kume):
        s.r, s.w, s.h = r, w, h
        s.im = Image.new("RGB", (w, h), zemin)
        s.d = ImageDraw.Draw(s.im)
        s.norm, s.kalin = r.choice(BASILI)
        s.elf = r.choice(EL[kume])
        s.murekkep = r.choice(MUREKKEP)
        s.kutular, s.satirlar = [], []

    def bas(s, x, y, t, b=24, kalin=False, renk=(30, 30, 30), sag=False):
        f = ImageFont.truetype(str(FONT / (s.kalin if kalin else s.norm)), b)
        if sag: x -= s.d.textlength(t, font=f)
        s.d.text((x, y), t, font=f, fill=renk)
        s.satirlar.append({"metin": t, "kaynak": "basili", "kutu": [round(v) for v in s.d.textbbox((x, y), t, font=f)]})
        return x + s.d.textlength(t, font=f)

    def el(s, x, y, t, b=36, enfazla=None):
        """El yazısı satırı: taban çizgisi y+b civarında, sığmazsa küçültülür."""
        r = s.r; b = int(b * r.uniform(.9, 1.15))
        f = ImageFont.truetype(str(FONT / s.elf), b)
        while enfazla and b > 16 and s.d.textlength(t, font=f) > enfazla:
            b -= 1; f = ImageFont.truetype(str(FONT / s.elf), b)
        x += r.randint(0, 12); k = []
        for kelime in t.split():
            yy = y + r.randint(-3, 3)
            s.d.text((x, yy), kelime, font=f, fill=s.murekkep)
            k.append(s.d.textbbox((x, yy), kelime, font=f))
            x += s.d.textlength(kelime + " ", font=f) + r.randint(-2, 5)
        k = np.array(k); kutu = [*k[:, :2].min(0), *k[:, 2:].max(0)]
        s.kutular.append((0, kutu))
        s.satirlar.append({"metin": t, "kaynak": "el_yazisi", "kutu": [round(float(v)) for v in kutu]})

    def deger(s, x, y, t, el, enfazla=None, b=36):
        if el: s.el(x, y - 8, t, b, enfazla)
        else: s.bas(x + 6, y + 4, t, 24)

    def cizgi(s, x1, y, x2, renk=(120, 120, 120)): s.d.line((x1, y, x2, y), fill=renk, width=1)

    def imza(s, x, y, w=220, h=90):
        r = s.r; n = r.randint(6, 11)
        px = np.linspace(0, 1, n) + np.array([r.uniform(-.09, .09) for _ in range(n)])
        py = np.array([r.uniform(0, 1) if i % 2 else r.uniform(.2, .8) for i in range(n)])
        t = np.linspace(0, n - 1, 260)
        def yumusak(p):
            v = np.interp(t, np.arange(n), p); c = np.ones(17) / 17
            return np.convolve(np.pad(v, 8, mode="edge"), c, "valid")
        xs, ys = x + yumusak(px) * w, y + yumusak(py) * h
        kal = r.randint(2, 4)
        s.d.line(list(zip(xs, ys)), fill=s.murekkep, width=kal, joint="curve")
        u = [xs.min(), ys.min(), xs.max(), ys.max()]
        if r.random() < .6:
            yy = y + h * r.uniform(.75, 1); yy2 = yy + r.randint(-14, 8)
            s.d.line((x + w * .1, yy, x + w * .95, yy2), fill=s.murekkep, width=kal)
            u = [min(u[0], x + w * .1), min(u[1], yy, yy2), max(u[2], x + w * .95), max(u[3], yy, yy2)]
        s.kutular.append((1, [u[0] - 3, u[1] - 3, u[2] + 3, u[3] + 3]))


def kisi(r): return f"{r.choice(AD)} {r.choice(SOYAD)}"
def tarih(r): return f"{r.randint(1, 28):02d}.{r.randint(1, 12):02d}.{r.randint(2024, 2027)}"
def iban(r): return "TR00 " + " ".join(f"{r.randint(0, 9999):04d}" for _ in range(5)) + f" {r.randint(0, 99):02d}"
def tl(n): return f"{n:,}".replace(",", ".") + ",00"
def acik(r, a=225): return tuple(r.randint(a, 255) for _ in range(3))
def koyu(r): return tuple(r.randint(10, 120) for _ in range(3))


def cek(r, k):
    b = Belge(r, 1400, r.randint(580, 660), acik(r), k); v = r.randrange(3); el = r.random() < .8; renk = koyu(r)
    n = r.randrange(500, 250000, 50)
    for y in range(0, b.h, r.randint(9, 16)): b.d.line((0, y, b.w, y + r.randint(-20, 20)), fill=tuple(max(0, c - 12) for c in b.im.getpixel((2, 2))))
    b.d.rectangle((14, 14, b.w - 14, b.h - 14), outline=renk, width=3)
    b.bas(50, 36, r.choice(BANKA).upper(), 40, True, renk)
    b.bas(50, 88, f"{r.choice(SEHIR)} Şubesi", 22)
    b.bas(500 if v != 1 else 620, 44, "ÇEK", 34, True, renk)
    b.bas(500 if v != 1 else 620, 88, f"Çek No: {r.randint(1000000, 9999999)}", 22)
    y0 = 40 if v != 2 else 100
    b.bas(870, y0, "Keşide Yeri", 20); b.cizgi(1000, y0 + 34, 1340); b.deger(1005, y0 - 4, r.choice(SEHIR), el, 320)
    b.bas(870, y0 + 56, "Keşide Tarihi", 20); b.cizgi(1010, y0 + 90, 1340); b.deger(1015, y0 + 52, tarih(r), el, 320)
    b.d.rectangle((960, 215, 1340, 280), outline=renk, width=2); b.bas(890, 232, "TL", 26, True); b.deger(975, 228, f"#{tl(n)}#", el, 350)
    b.bas(50, 230, "Bu çek karşılığında", 24); b.cizgi(290, 266, 860); b.deger(295, 226, r.choice([kisi(r), r.choice(FIRMA)]), el, 550)
    b.bas(50, 318, "emrine yalnız", 24); b.cizgi(220, 354, 1130); b.deger(225, 314, yaziyla(n), el, 890); b.bas(1145, 318, "Türk Lirası ödeyiniz.", 20)
    b.bas(50, 400, kisi(r) if r.random() < .5 else r.choice(FIRMA), 22, True); b.bas(50, 432, f"Hesap No: {r.randint(10**7, 10**8 - 1)}", 20); b.bas(50, 462, iban(r), 20)
    b.bas(1010, 385, "Keşideci İmzası", 20); b.imza(980 + r.randint(0, 60), 412, r.randint(180, 280), r.randint(60, 95))
    b.bas(200, b.h - 62, f"⑈{r.randint(10**6, 10**7 - 1)}⑈ {r.randint(1000, 9999)}⑆ {r.randint(10**9, 10**10 - 1)}".replace("⑈", "|").replace("⑆", ":"), 30)
    return b


def senet(r, k):
    b = Belge(r, 1400, r.randint(640, 740), acik(r, 232), k); v = r.randrange(3); el = r.random() < .85; renk = koyu(r); n = r.randrange(1000, 150000, 250)
    b.d.rectangle((12, 12, b.w - 12, b.h - 12), outline=renk, width=2)
    x0 = 50
    if v == 1:
        b.d.rectangle((12, 12, 70, b.h - 12), fill=renk); x0 = 100
    b.bas(x0 + (440 if v == 2 else 0), 34, r.choice(["EMRE MUHARRER SENET", "BONO", "SENET"]), 36, True, renk)
    for i, (e, d, w) in enumerate([("Ödeme Günü", tarih(r), 270), ("Türk Lirası", f"#{tl(n)}#", 270), ("No", str(r.randint(1, 48)), 110)]):
        x = [x0, x0 + 420, x0 + 840][i]; b.d.rectangle((x, 100, x + w + 110, 180), outline=renk, width=2)
        b.bas(x + 10, 106, e, 18); b.deger(x + 40, 132, d, el, w, 34)
    y = 215
    b.bas(x0, y, "İşbu emre muharrer senedin mukabilinde", 23); b.cizgi(x0 + 480, y + 34, x0 + 800); b.deger(x0 + 485, y - 4, tarih(r), el, 300); b.bas(x0 + 815, y, "tarihinde Sayın", 23)
    b.cizgi(x0, y + 90, x0 + 640); b.deger(x0 + 5, y + 50, kisi(r), el, 620); b.bas(x0 + 655, y + 56, "veya emrühavalesine yukarıda yazılı yalnız", 23)
    b.cizgi(x0, y + 146, x0 + 860); b.deger(x0 + 5, y + 106, yaziyla(n), el, 840); b.bas(x0 + 875, y + 112, "Türk Lirası ödeyeceğim.", 23)
    b.bas(x0, y + 164, f"Bedeli {r.choice(['malen', 'nakden'])} ahzolunmuştur. İhtilaf vukuunda {r.choice(SEHIR)} mahkemeleri yetkilidir.", 21)
    y += 215; b.bas(x0, y, "Ödeyecek", 22, True, renk)
    for e, d in [("Adı Soyadı", kisi(r)), ("Adresi", f"{r.choice(SOYAD)} Mah. No:{r.randint(1, 90)} {r.choice(SEHIR)}"), ("T.C. No", "0" + str(r.randint(10**9, 10**10 - 1)))]:
        y += 44; b.bas(x0, y, e, 20); b.cizgi(x0 + 130, y + 32, x0 + 640); b.deger(x0 + 135, y - 4, d, el, 490, 30)
    b.bas(x0 + 760, y - 120, "Düzenleme Tarihi", 20); b.deger(x0 + 940, y - 126, tarih(r), el, 280, 32)
    b.bas(x0 + 760, y - 66, "İmza", 20); b.imza(x0 + 850, y - 70, r.randint(180, 270), r.randint(65, 95))
    if r.random() < .3: b.imza(x0 + 1060, y - 60, 160, 70)
    return b


def makbuz(r, k):
    b = Belge(r, r.choice([1000, 1100, 1200]), r.randint(720, 860), acik(r, 235), k); v = r.randrange(3); el = r.random() < .85; renk = koyu(r); n = r.randrange(50, 30000, 10)
    if v: b.d.rectangle((16, 16, b.w - 16, b.h - 16), outline=renk, width=3)
    b.bas(45, 40, r.choice(FIRMA), 32, True, renk); b.bas(45, 86, f"{r.choice(SOYAD)} Cad. No:{r.randint(1, 200)} {r.choice(SEHIR)}", 20)
    b.bas(b.w - 50, 40, r.choice(["TAHSİLAT MAKBUZU", "MAKBUZ", "PARA MAKBUZU"]), 32, True, renk, sag=True)
    b.bas(b.w - 50, 86, f"Seri {r.choice('ABCD')} No: {r.randint(1, 99999):05d}", 22, renk=(170, 30, 30), sag=True)
    y = 150; b.bas(b.w - 390, y, "Tarih", 22); b.cizgi(b.w - 320, y + 34, b.w - 50); b.deger(b.w - 315, y - 4, tarih(r), el, 250)
    alan = [("Sayın", kisi(r)), ("Yalnız", yaziyla(n) + " TL"), ("Açıklama", r.choice(NEDEN).capitalize()), ("Ödeme şekli", r.choice(["Nakit", "Havale", "Kredi kartı"]))]
    if v == 2: alan[0], alan[2] = alan[2], alan[0]
    for e, d in alan:
        y += 68; b.bas(45, y, e, 23); b.cizgi(200, y + 36, b.w - 60); b.deger(205, y - 4, d, el, b.w - 280)
    y += 80; b.d.rectangle((45, y, 420, y + 70), outline=renk, width=2); b.bas(58, y + 20, "TOPLAM", 22, True); b.deger(175, y + 16, f"{tl(n)} TL", el, 235)
    b.bas(b.w - 380, y, "Tahsil Eden", 22); b.deger(b.w - 390, y + 34, kisi(r), el, 340, 30); b.imza(b.w - 370, y + 85, r.randint(170, 260), r.randint(60, 85))
    if r.random() < .35:
        cx, cy = 560, y + 80; b.d.ellipse((cx - 75, cy - 75, cx + 75, cy + 75), outline=renk, width=4); b.bas(cx - 48, cy - 14, "TAHSİL", 24, True, renk)
    return b


def dekont(r, k):
    b = Belge(r, 1000, r.randint(1150, 1400), acik(r, 246), k); v = r.randrange(3); renk = koyu(r); n = r.randrange(100, 200000, 25); banka = r.choice(BANKA)
    if v == 0: b.d.rectangle((0, 0, b.w, 110), fill=renk); b.bas(45, 32, banka, 40, True, (255, 255, 255))
    else: b.bas(45, 32, banka, 40, True, renk); b.d.line((40, 96, b.w - 40, 96), fill=renk, width=4)
    b.bas(b.w - 45, 130, r.choice(["DEKONT", "HAVALE DEKONTU", "EFT DEKONTU", "HESAP DEKONTU"]), 32, True, sag=True)
    ucret = r.choice([0, 5, 10, 25])
    s = [("İşlem Tarihi", f"{tarih(r)} {r.randint(8, 18):02d}:{r.randint(0, 59):02d}"), ("Referans No", str(r.randint(10**11, 10**12 - 1))), ("Şube", r.choice(SEHIR)),
         ("Gönderen", kisi(r).upper().replace("i", "İ")), ("Gönderen IBAN", iban(r)), ("Alıcı", r.choice([kisi(r), r.choice(FIRMA)])), ("Alıcı IBAN", iban(r)),
         ("İşlem Tutarı", f"{tl(n)} TL"), ("Masraf", f"{tl(ucret)} TL"), ("Toplam", f"{tl(n + ucret)} TL"), ("Açıklama", r.choice(NEDEN).capitalize())]
    if r.random() < .5: s.insert(3, s.pop(1))
    y, adim = 210, r.randint(50, 62)
    for i, (e, d) in enumerate(s):
        if v == 1: b.d.rectangle((40, y - 10, b.w - 40, y + adim - 10), outline=(170, 170, 170))
        elif v == 2 and i % 2 == 0: b.d.rectangle((40, y - 10, b.w - 40, y + adim - 10), fill=(232, 236, 242))
        b.bas(55, y, e, 22, True); b.bas(340, y, d, 22); y += adim
    b.bas(45, y + 20, f"Yalnız {yaziyla(n + ucret)} Türk Lirası", 21)
    b.bas(45, b.h - 60, "Bu belge bilgilendirme amacıyla düzenlenmiştir.", 18, renk=(110, 110, 110))
    if r.random() < .5:
        b.bas(640, y + 65, "Müşteri İmzası", 20); b.imza(630, y + 95, r.randint(170, 260), r.randint(60, 90))
        if r.random() < .6: b.el(50, y + 100, r.choice(["Teslim aldım", "Ödendi", "Aslı görüldü", kisi(r)]), 36, 500)
    return b


def boz(b, r, foto):
    """Belgeyi tarama veya telefon fotoğrafına benzetir; kutuları aynı dönüşümle taşır."""
    g = np.random.default_rng(r.randrange(2**32)); pay = r.randint(40, 110) if foto else r.randint(0, 12)
    W, H = b.w + 2 * pay, b.h + 2 * pay; e = pay * .8 if foto else 4
    aci = np.deg2rad(r.uniform(-3, 3) if foto else r.uniform(-.9, .9)); c, s = np.cos(aci), np.sin(aci)
    src = np.float32([[0, 0], [b.w, 0], [b.w, b.h], [0, b.h]]); m = np.array([b.w / 2, b.h / 2])
    dst = np.float32((src - m) @ np.array([[c, s], [-s, c]]) + m + pay + g.uniform(-e / 2, e / 2, (4, 2)))
    M = cv2.getPerspectiveTransform(src, dst)
    zemin = np.full((H, W, 3), g.integers(60, 190, 3) if foto else 250, np.float32)
    if foto: zemin += cv2.resize(g.normal(0, 14, (H // 6, W // 6, 1)).astype(np.float32), (W, H))[..., None]
    a = cv2.warpPerspective(np.asarray(b.im)[..., ::-1].astype(np.float32), M, (W, H), flags=cv2.INTER_AREA)
    mk = cv2.warpPerspective(np.ones((b.h, b.w), np.float32), M, (W, H))[..., None]; a = a * mk + zemin * (1 - mk)
    if foto:
        yon = r.uniform(0, 6.28); X, Y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H)); a *= (1 - r.uniform(.05, .3) * (X * np.cos(yon) + Y * np.sin(yon) + 1) / 2)[..., None]
    if r.random() < (.6 if foto else .3): a = cv2.GaussianBlur(a, (0, 0), r.uniform(.5, 1.3))
    a = np.clip(a + g.normal(0, r.uniform(1, 7), a.shape), 0, 255).astype(np.uint8)
    def tasi(k):
        p = cv2.perspectiveTransform(np.float32([[[k[0], k[1]], [k[2], k[1]], [k[2], k[3]], [k[0], k[3]]]]), M)[0]
        x1, y1 = p.min(0); x2, y2 = p.max(0); return [max(0, x1), max(0, y1), min(W, x2), min(H, y2)]
    return a, tasi


def uret(is_):
    tur, i, kume, cikti, tohum = is_
    r = random.Random(f"{tohum}-{tur}-{i}"); b = globals()[tur](r, kume); foto = r.random() < .5
    a, tasi = boz(b, r, foto); H, W = a.shape[:2]; ad = f"{tur}_{i:05d}"; cikti = Path(cikti)
    cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, r.randint(65, 95)])[1].tofile(str(cikti / "goruntuler" / kume / f"{ad}.jpg"))
    y = []
    for c, k in b.kutular:
        x1, y1, x2, y2 = tasi(k); y.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    (cikti / "etiketler" / kume / f"{ad}.txt").write_text("\n".join(y), encoding="utf8")
    return {"dosya": f"goruntuler/{kume}/{ad}.jpg", "tur": tur, "kume": kume, "gorunum": "foto" if foto else "tarama", "el_yazisi_tipi": b.elf, "kaynak": "sentetik",
            "satirlar": [{**s, "kutu": [round(float(v)) for v in tasi(s["kutu"])]} for s in b.satirlar]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--adet", type=int, default=300, help="tür başına belge"); p.add_argument("--cikti", default="veri_seti")
    p.add_argument("--tohum", type=int, default=2026); p.add_argument("--surec", type=int, default=6); a = p.parse_args()
    for t in ("goruntuler", "etiketler"):
        for k in EL: (Path(a.cikti) / t / k).mkdir(parents=True, exist_ok=True)
    kume = lambda i: "train" if i % 10 < 7 else "val" if i % 10 < 8.5 and (i % 10 == 7 or i // 10 % 2) else "test"
    isler = [(t, i, kume(i), a.cikti, a.tohum) for t in TURLER for i in range(a.adet)]
    with Pool(a.surec) as h: kayit = h.map(uret, isler, chunksize=8)
    with open(Path(a.cikti) / "belgeler.jsonl", "w", encoding="utf8") as f:
        for x in kayit: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(kayit), "belge üretildi")
