"""FastAPI uygulaması: SDD 6.2'deki uç noktalar.

Çalıştırma: python -m uvicorn arka_yuz.main:app --host 127.0.0.1 --port 8000
"""
import io
import logging
import shutil
import uuid
from urllib.parse import quote
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from . import ayarlar, depo, dosya
from .isci import Yonetici

log = logging.getLogger("bm495")
yonetici = Yonetici()


@asynccontextmanager
async def omur(app):
    yonetici.baslat()
    yield
    yonetici.durdur()


app = FastAPI(title="Doküman Sınıflandırma ve OCR Sistemi", version="0.2", lifespan=omur)


def hata(durum, kod, mesaj): return HTTPException(durum, {"error_code": kod, "message": mesaj})


@app.exception_handler(HTTPException)
async def _http_hatasi(_: Request, e: HTTPException):
    return JSONResponse(e.detail if isinstance(e.detail, dict) else {"error_code": "http_error", "message": str(e.detail)}, e.status_code)


@app.exception_handler(RequestValidationError)
async def _gecersiz_istek(_: Request, e):
    return JSONResponse({"error_code": "invalid_request", "message": "İstek eksik veya geçersiz."}, 400)


@app.exception_handler(Exception)
async def _beklenmeyen(_: Request, e):
    return JSONResponse({"error_code": "internal_error", "message": "Beklenmeyen bir sunucu hatası oluştu."}, 500)


def _is(document_id: uuid.UUID) -> dict:
    k = depo.belge_isi(document_id.hex)
    if not k:
        raise hata(404, "not_found", "Belge bulunamadı.")
    return k


@app.get("/api/config")
def yapilandirma():
    return {"max_file_size": ayarlar.MAX_DOSYA, "max_pdf_pages": ayarlar.MAX_SAYFA}


@app.post("/api/documents", status_code=202)
def yukle(file: UploadFile = File(...)):
    hazir_degil = hata(503, "worker_unavailable", "Model henüz hazır değil. Biraz sonra yeniden deneyin.")
    if not yonetici.hazir_mi():
        raise hazir_degil
    ad = PureWindowsPath(file.filename or "").name[:200]
    veri = file.file.read(ayarlar.MAX_DOSYA + 1)
    try:
        uzanti, sayfa = dosya.dogrula(ad, veri)
    except dosya.DosyaHatasi as e:
        raise hata(400, e.kod, e.mesaj)
    document_id, job_id = uuid.uuid4().hex, uuid.uuid4().hex
    dizin = depo.belge_dizini(document_id)
    dizin.mkdir(parents=True)
    (dizin / f"asil{uzanti}").write_bytes(veri)
    depo.yaz(dizin / "belge.json", {"job_id": job_id})
    kayit = {"job_id": job_id, "document_id": document_id, "file_name": ad, "status": "pending", "extension": uzanti,
             "page_count": sayfa, "uploaded_at": datetime.now(timezone.utc).isoformat()}
    if not yonetici.ekle(kayit):
        shutil.rmtree(dizin)
        raise hazir_degil
    return {"document_id": document_id, "job_id": job_id, "status": "pending"}


@app.get("/api/documents")
def listele():
    return [{a: k[a] for a in ("document_id", "job_id", "file_name", "uploaded_at", "status")} for k in depo.tum_isler()]


@app.get("/api/jobs/{job_id}")
def durum(job_id: uuid.UUID):
    k = depo.is_oku(job_id.hex)
    if not k:
        raise hata(404, "not_found", "İşlem bulunamadı.")
    return {a: k[a] for a in ("job_id", "document_id", "file_name", "status", "error") if a in k}


@app.get("/api/documents/{document_id}/results")
def sonuclar(document_id: uuid.UUID):
    if _is(document_id)["status"] != "completed":
        raise hata(409, "not_completed", "Belgenin işlenmesi tamamlanmadı.")
    return depo.oku(depo.belge_dizini(document_id.hex) / "sonuc.json")


TUR = {"cheque": "Çek", "promissory_note": "Senet", "invoice": "Fatura", "receipt": "Makbuz", "bank_slip": "Banka dekontu"}


@app.get("/api/documents/{document_id}/export")
def disa_aktar(document_id: uuid.UUID):
    s = sonuclar(document_id)
    satir = [s["file_name"]]
    for p in s["pages"]:
        satir += ["", f"=== Sayfa {p['page_number']} ==="]
        if "error" in p:
            satir.append(p["error"]["message"])
            continue
        if not p.get("category"):
            satir.append("Bu belge metin tanıma eklenmeden önce işlenmiş. Metin için yeniden yükleyin.")
            continue
        satir.append(f"Belge türü: {TUR[p['category']]} (skor {p['confidence']:.2f}, yöntem {p['confidence_method']})")
        for baslik, metin in (("El yazısı", [t["text"] for t in p["handwriting_texts"]]), ("Basılı metin", [t["text"] for t in p["printed_texts"]]), ("Birleştirilmiş metin", [p["full_text"]])):
            satir += ["", f"[{baslik}]", *([m for m in metin if m] or ["(yok)"])]
    ad = quote(Path(s["file_name"]).stem + ".txt", safe="")
    return Response("\n".join(satir).encode("utf-8-sig"), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{ad}", "Cache-Control": "no-store"})


@app.get("/api/documents/{document_id}/pages/{page_number}/image")
def sayfa(document_id: uuid.UUID, page_number: int):
    k = _is(document_id)
    if not 1 <= page_number <= k["page_count"]:
        raise hata(404, "not_found", "Sayfa bulunamadı.")
    g, _ = dosya.sayfa_goruntusu(depo.belge_dizini(document_id.hex) / f"asil{k['extension']}", page_number)
    b = io.BytesIO()
    g.save(b, "JPEG", quality=90)
    return Response(b.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.delete("/api/documents/{document_id}")
def sil(document_id: uuid.UUID):
    k = _is(document_id)
    if k["status"] in ("pending", "processing"):
        raise hata(409, "in_progress", "İşlemi süren belge silinemez.")
    depo.sil(k)
    return {"document_id": document_id.hex, "deleted": True}


@app.get("/", include_in_schema=False)
def ana_sayfa():
    return FileResponse(Path(__file__).parent / "statik" / "index.html")
