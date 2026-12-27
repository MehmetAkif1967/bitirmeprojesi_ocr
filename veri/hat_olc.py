"""Birleşik hattı iki sentetik test kümesinin tamamında ölçer: python veri/hat_olc.py"""
import collections
import json
import sys
import time
from pathlib import Path

from PIL import Image

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from arka_yuz.hat import Hat

TUR = {"cek": "cheque", "senet": "promissory_note", "fatura": "invoice", "makbuz": "receipt", "dekont": "bank_slip"}
KUME = {
    "veri_seti (sınıflandırıcının hiç görmediği üretici)": [(p, TUR[p.name.split("_")[0]]) for p in sorted((KOK / "veri_seti/goruntuler/test").glob("*.jpg"))],
    "synthetic_pilot (aynı üretici, görülmemiş şablon)": [(p, p.parent.name.lower()) for p in sorted((KOK / "ocr_document/data/synthetic_pilot/images/test").glob("*/*.jpg"))],
}
hat, sonuc = Hat(), {}
for ad, belgeler in KUME.items():
    tablo, yontem, t = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), time.time()
    for yol, tur in belgeler:
        r = hat.isle(Image.open(yol).convert("RGB"))
        tablo[tur][r["category"]] += 1
        yontem[r["confidence_method"]]["doğru" if r["category"] == tur else "yanlış"] += 1
    dogru = sum(tablo[x][x] for x in tablo)
    f1 = [2 * tablo[x][x] / (sum(tablo[x].values()) + sum(tablo[y][x] for y in tablo)) for x in tablo]
    sonuc[ad] = {"belge": len(belgeler), "dogru": dogru, "dogruluk": round(dogru / len(belgeler), 4), "macro_f1": round(sum(f1) / len(f1), 4),
                 "sayfa_basi_ms": round(1000 * (time.time() - t) / len(belgeler)), "yontem": yontem, "karisiklik": tablo}
    print(ad, json.dumps(sonuc[ad], ensure_ascii=False), flush=True)
(KOK / "modeller" / "hat_sonucu.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf8")
