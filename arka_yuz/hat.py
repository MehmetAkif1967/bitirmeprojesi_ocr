"""Belge işleme hattı: tespit, maskeleme, metin tanıma, birleştirme ve sınıflandırma.

Aşamaların kodu ocr_document/modules içindedir; bu dosya onları web uygulamasına bağlar.
"""
import numpy as np
import torch

from ocr_document import config
from ocr_document.modules.detector import HandwritingDetector
from ocr_document.modules.early_exit import run_early_exit
from ocr_document.modules.htr_trocr import HandwritingRecognizer
from ocr_document.modules.multimodal_clf import MultimodalClassifierWrapper
from ocr_document.modules.ocr_paddle import PrintedTextRecognizer
from ocr_document.modules.spatial_merger import merge_text_spatially

from . import ayarlar

TIP = {"el_yazisi": "handwriting", "imza": "signature"}


class Hat:
    def __init__(self):
        cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        self.tespit = HandwritingDetector(str(ayarlar.MODEL), cihaz, ayarlar.GUVEN_ESIGI)
        self.el_yazisi = HandwritingRecognizer(config.TROCR_MODEL_NAME, cihaz)
        self.basili = PrintedTextRecognizer(device=cihaz)
        self.siniflandirici = MultimodalClassifierWrapper(config.BERTURK_MODEL_NAME, config.CLASSES, cihaz, str(ayarlar.SINIFLANDIRICI))
        self.tespit.detect_and_mask(np.full((64, 64, 3), 255, np.uint8))  # ısındırma

    def isle(self, goruntu) -> dict:
        """Bir sayfayı işler. Kutular verilen görüntünün kendi boyutundadır."""
        oran = min(1.0, ayarlar.UZUN_KENAR / max(goruntu.size))
        g = np.array(goruntu if oran == 1 else goruntu.resize((max(1, round(goruntu.width * oran)), max(1, round(goruntu.height * oran)))))
        sx, sy = goruntu.width / g.shape[1], goruntu.height / g.shape[0]

        def kutu(b): return [round(max(0, b[0]) * sx, 1), round(max(0, b[1]) * sy, 1), round(min(b[2], g.shape[1]) * sx, 1), round(min(b[3], g.shape[0]) * sy, 1)]
        def metinler(bloklar): return [{"text": b["text"], "confidence": round(b["confidence"], 4), "bbox": kutu(b["bbox"])} for b in bloklar]

        t = self.tespit.detect_and_mask(g)
        el = self.el_yazisi.recognize_crops(t["crops"])
        basili = self.basili.recognize(t["masked_image"])
        metin, _ = merge_text_spatially(basili, el, config.LINE_Y_TOLERANCE_RATIO)
        s = run_early_exit(metin) or self.siniflandirici.predict(g, metin)
        return {"detections": [{"type": TIP[d["label"]], "confidence": round(d["confidence"], 4), "bbox": kutu(d["bbox"])} for d in t["detections"]],
                "category": s["predicted_class"].lower(), "confidence": round(s["confidence"], 4), "confidence_method": s["method"],
                "low_confidence": s["method"] != "rule_match_ratio" and s["confidence"] < ayarlar.DUSUK_GUVEN,
                "handwriting_texts": metinler(el), "printed_texts": metinler(basili), "full_text": metin}
