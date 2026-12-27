import io
import uuid
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from arka_yuz import ayarlar, depo, main
from conftest import bekle

TEST = Path(__file__).parent.parent / "veri_seti" / "goruntuler" / "test"
ETIKET = TEST.parents[1] / "etiketler/test"
# Hem el yazısı (0) hem imza (1) etiketi olan ilk çek
CEK = next(y for y in sorted(TEST.glob("cek_*.jpg")) if {s[0] for s in (ETIKET / f"{y.stem}.txt").read_text().splitlines()} == {"0", "1"}).read_bytes()


def gonder(c, ad, veri): return c.post("/api/documents", files={"file": (ad, veri)})


def isle(c, ad, veri):
    r = gonder(c, ad, veri)
    assert r.status_code == 202 and r.json()["status"] == "pending"
    j = bekle(lambda: (d := c.get(f"/api/jobs/{r.json()['job_id']}").json())["status"] in ("completed", "failed") and d)
    assert j["status"] == "completed", j
    return j, c.get(f"/api/documents/{j['document_id']}/results").json()


def pdf(n, **k):
    d = pymupdf.open()
    for _ in range(n):
        d.new_page().insert_image(pymupdf.Rect(40, 40, 555, 300), stream=CEK)
    return d.tobytes(**k)


def test_model_hazir_degilken_503(istemci):
    assert istemci.ilk_yukleme.status_code == 503 and istemci.ilk_yukleme.json()["error_code"] == "worker_unavailable"


def test_config(istemci):
    assert istemci.get("/api/config").json() == {"max_file_size": ayarlar.MAX_DOSYA, "max_pdf_pages": ayarlar.MAX_SAYFA}


def test_goruntu_islenir(istemci):
    j, s = isle(istemci, "çek örneği.jpg", CEK)
    p = s["pages"][0]
    assert s["file_name"] == j["file_name"] == "çek örneği.jpg"
    assert "signature" in {d["type"] for d in p["detections"]}
    assert p["category"] == "cheque" and p["confidence_method"] in ("rule_match_ratio", "softmax_probability") and 0 <= p["confidence"] <= 1
    assert p["printed_texts"] and p["handwriting_texts"] and p["full_text"]
    for t in p["printed_texts"] + p["handwriting_texts"]:
        assert 0 <= t["bbox"][0] < t["bbox"][2] <= p["width"] + 1 and 0 <= t["confidence"] <= 1
    for d in p["detections"]:
        x1, y1, x2, y2 = d["bbox"]
        assert 0 <= x1 < x2 <= p["width"] and 0 <= y1 < y2 <= p["height"]
    g = istemci.get(f"/api/documents/{j['document_id']}/pages/1/image")
    assert Image.open(io.BytesIO(g.content)).size == (p["width"], p["height"])
    assert j["document_id"] in [d["document_id"] for d in istemci.get("/api/documents").json()]


def test_telefon_yonu_koordinatlarla_uyumlu(istemci):
    b, e = io.BytesIO(), Image.Exif()
    e[0x0112] = 6
    Image.new("RGB", (300, 200), "white").save(b, "JPEG", exif=e)
    j, s = isle(istemci, "foto.JPG", b.getvalue())
    g = istemci.get(f"/api/documents/{j['document_id']}/pages/1/image")
    assert Image.open(io.BytesIO(g.content)).size == (200, 300) == (s["pages"][0]["width"], s["pages"][0]["height"])


def test_cok_sayfali_pdf(istemci):
    j, s = isle(istemci, "iki.pdf", pdf(2))
    assert [p["page_number"] for p in s["pages"]] == [1, 2] and all(p["detections"] for p in s["pages"])
    assert istemci.get(f"/api/documents/{j['document_id']}/pages/2/image").status_code == 200
    x = istemci.get(f"/api/documents/{j['document_id']}/export")
    assert x.status_code == 200 and "attachment" in x.headers["content-disposition"]
    m = x.content.decode("utf-8-sig")
    assert m.index("Sayfa 1") < m.index("[El yazısı]") < m.index("[Basılı metin]") < m.index("Sayfa 2")
    for n in (0, 3):
        assert istemci.get(f"/api/documents/{j['document_id']}/pages/{n}/image").status_code == 404


@pytest.mark.parametrize("ad,veri,kod", [
    ("a.txt", b"metin", "unsupported_format"), ("a.png", b"", "empty_file"), ("a.jpg", b"bozuk", "corrupt_file"),
    ("a.png", CEK, "corrupt_file"), ("a.jpg", CEK[:3000], "corrupt_file"), ("a.pdf", CEK, "corrupt_file"),
    ("a.pdf", pdf(1, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y"), "encrypted_pdf"),
    ("a.pdf", pdf(ayarlar.MAX_SAYFA + 1), "too_many_pages")])
def test_gecersiz_dosyalar(istemci, ad, veri, kod):
    once = len(istemci.get("/api/documents").json())
    r = gonder(istemci, ad, veri)
    assert (r.status_code, r.json()["error_code"]) == (400, kod) and r.json()["message"]
    assert len(istemci.get("/api/documents").json()) == once


def test_buyuk_dosya(istemci, monkeypatch):
    monkeypatch.setattr(ayarlar, "MAX_DOSYA", 1000)
    assert gonder(istemci, "a.jpg", CEK).json()["error_code"] == "file_too_large"


def test_dosya_adi_yolu_etkilemez(istemci):
    j, _ = isle(istemci, "..\\..\\kotu.jpg", CEK)
    assert j["file_name"] == "kotu.jpg"
    assert sorted(p.name for p in depo.belge_dizini(j["document_id"]).iterdir()) == ["asil.jpg", "belge.json", "sonuc.json"]


def test_silme(istemci):
    j, _ = isle(istemci, "sil.jpg", CEK)
    u = f"/api/documents/{j['document_id']}"
    assert istemci.delete(u).status_code == 200 and not depo.belge_dizini(j["document_id"]).exists()
    assert istemci.get(f"/api/jobs/{j['job_id']}").status_code == istemci.delete(u).status_code == istemci.get(u + "/results").status_code == 404


def test_gecersiz_ve_bilinmeyen_kimlik(istemci):
    assert istemci.get("/api/jobs/abc").status_code == 400
    assert istemci.get(f"/api/jobs/{uuid.uuid4()}").status_code == 404
    assert istemci.post("/api/documents").status_code == 400


def test_isci_cokerse_yarim_is_failed_bekleyen_is_tamamlanir(istemci):
    yarim, _ = isle(istemci, "yarim.jpg", CEK)
    bekleyen, _ = isle(istemci, "bekleyen.jpg", CEK)
    depo.is_guncelle(yarim["job_id"], "processing")
    depo.is_guncelle(bekleyen["job_id"], "pending")
    u = f"/api/documents/{yarim['document_id']}"
    assert istemci.get(u + "/export").status_code == istemci.get(u + "/results").status_code == istemci.delete(u).status_code == 409
    eski = main.yonetici.surec
    eski.terminate()
    bekle(lambda: main.yonetici.surec is not eski and main.yonetici.hazir_mi())
    assert istemci.get(f"/api/jobs/{yarim['job_id']}").json()["error"]["error_code"] == "worker_stopped"
    bekle(lambda: istemci.get(f"/api/jobs/{bekleyen['job_id']}").json()["status"] == "completed")


def test_erken_cikis_buyuk_harfli_turkce():
    from ocr_document.modules.early_exit import run_early_exit
    for metin, tur in (("E-ARŞİV FATURA\nFATURA TARİHİ: 01.01.2026", "Invoice"), ("KEŞİDE TARİHİ ÇEK NO: 5", "Cheque"), ("e-Fatura\nFatura Tarihi", "Invoice")):
        assert run_early_exit(metin)["predicted_class"] == tur
    assert run_early_exit("") is None and run_early_exit("fatura no") is None


def test_imza_maskelenir_ama_metne_cevrilmez():
    import numpy as np
    from ocr_document.modules.detector import HandwritingDetector
    d = HandwritingDetector(str(ayarlar.MODEL), "cpu")
    g = np.array(Image.open(io.BytesIO(CEK)).convert("RGB"))
    s = d.detect_and_mask(g)
    assert len(s["crops"]) == sum(k["label"] == "el_yazisi" for k in s["detections"]) < len(s["detections"])
    for k in s["detections"]:
        x1, y1, x2, y2 = k["bbox"]
        assert (s["masked_image"][y1:y2, x1:x2] == 255).all() and not (g[y1:y2, x1:x2] == 255).all()
