"""İşçi süreci ve yöneticisi. Modeller yalnızca işçi sürecinin belleğine yüklenir (SDD 6.1, 6.5)."""
import logging
import multiprocessing as mp
import os
import threading

from . import depo, dosya

log = logging.getLogger("bm495")
ASAMALAR = ["detection", "handwriting_ocr", "printed_ocr", "merge", "classification"]
BOS_SONUC = {"category": None, "confidence": None, "confidence_method": None, "low_confidence": None, "handwriting_texts": None, "printed_texts": None, "full_text": None}


def belge_isle(hat, kayit):
    """Sayfaları sırayla işler. Bir sayfadaki hata diğerlerini durdurmaz (SRS NFR-16)."""
    dizin = depo.belge_dizini(kayit["document_id"])
    yol = dizin / f"asil{kayit['extension']}"
    sayfalar = []
    for no in range(1, kayit["page_count"] + 1):
        s = {"page_number": no, **BOS_SONUC}
        try:
            g, dpi = dosya.sayfa_goruntusu(yol, no)
            s.update(width=g.width, height=g.height, dpi=dpi, **hat.isle(g))
        except Exception:
            log.exception("sayfa işlenemedi job_id=%s document_id=%s sayfa=%s", kayit["job_id"], kayit["document_id"], no)
            s["error"] = {"error_code": "page_failed", "message": "Bu sayfa işlenemedi."}
        sayfalar.append(s)
    if all("error" in s for s in sayfalar):
        raise RuntimeError("hiçbir sayfa işlenemedi")
    depo.yaz(dizin / "sonuc.json", {"document_id": kayit["document_id"], "job_id": kayit["job_id"], "file_name": kayit["file_name"],
                                    "completed_stages": ASAMALAR, "pages": sayfalar})


def isci_ana(kuyruk, hazir):
    os.environ["YOLO_OFFLINE"] = "true"  # belge işlerken dışarıya bağlantı kurulmaz (SRS NFR-19)
    logging.basicConfig(level=logging.INFO)
    from .hat import Hat
    hat = Hat()  # hazır modeller yalnızca burada, ilk açılışta indirilir
    os.environ["HF_HUB_OFFLINE"] = "1"
    hazir.set()
    while (job_id := kuyruk.get()) is not None:
        try:
            kayit = depo.is_oku(job_id)
            if not kayit or kayit["status"] != "pending":
                continue
            depo.is_guncelle(job_id, "processing")
            belge_isle(hat, kayit)
            depo.is_guncelle(job_id, "completed")
        except Exception:
            log.exception("işlem başarısız job_id=%s", job_id)
            depo.is_guncelle(job_id, "failed", {"error_code": "processing_failed", "message": "Belge işlenirken bir hata oluştu."})


class Yonetici:
    """İşçiyi başlatır, izler; beklenmedik biçimde kapanırsa yarım işleri failed yapıp yeniden başlatır."""

    MAX_DENEME = 3

    def __init__(self):
        self.ctx, self.kilit, self.dur, self.surec, self.deneme = mp.get_context("spawn"), threading.Lock(), threading.Event(), None, 0

    def baslat(self):
        depo.hazirla()
        with self.kilit:
            self._yeni_surec()
        self.izleyici = threading.Thread(target=self._izle, daemon=True)
        self.izleyici.start()

    def _yeni_surec(self):
        self.kuyruk, self.hazir = self.ctx.Queue(), self.ctx.Event()
        for k in reversed(depo.tum_isler()):
            if k["status"] == "processing":
                depo.is_guncelle(k["job_id"], "failed", {"error_code": "worker_stopped", "message": "İşlem yarıda kaldı. Belgeyi yeniden yükleyin."})
            elif k["status"] == "pending":
                self.kuyruk.put(k["job_id"])
        self.surec = self.ctx.Process(target=isci_ana, args=(self.kuyruk, self.hazir), daemon=True)
        self.surec.start()

    def _izle(self):
        while not self.dur.wait(0.5):
            with self.kilit:
                if self.surec.is_alive():
                    if self.hazir.is_set():
                        self.deneme = 0
                    continue
                if self.deneme >= self.MAX_DENEME:
                    continue
                self.deneme += 1
                log.error("işçi süreci kapandı (kod %s), yeniden başlatılıyor", self.surec.exitcode)
                self._yeni_surec()

    def hazir_mi(self): return bool(self.surec and self.surec.is_alive() and self.hazir.is_set())

    def ekle(self, kayit) -> bool:
        """Durum dosyasını yazıp işi kuyruğa koyar; işçi hazır değilse False döner."""
        with self.kilit:
            if not self.hazir_mi():
                return False
            depo.is_yaz(kayit)
            self.kuyruk.put(kayit["job_id"])
            return True

    def durdur(self):
        self.dur.set()
        self.izleyici.join(5)
        self.kuyruk.put(None)
        self.surec.join(5)
        if self.surec.is_alive():
            self.surec.terminate()
